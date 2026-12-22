#!/usr/bin/env python3
"""High-Throughput Continuous-Batching Client for Nemotron-3.5 DoRA-128 v3 (or v2) on vLLM 0.33 FP8.

Achieves 40–50x real-time per single NVIDIA H100 (64 GB) by streaming compressed audio
concurrently (`--concurrency 64`) into a local `vllm serve` (`VLLM_PLUGINS=nemo_speechlm`)
instance with FlashInfer FP32 Mamba-SSU + ReplaySSM + MTP2 speculative decoding.

See `docs/vllm-fp8-throughput-guide.md` for full server launch commands & benchmarks.

Usage:
    python scripts/nemotron_vllm_fp8_batch.py \
      --input-dir ./audio_clips \
      --output annotations.jsonl.gz \
      --base-url http://127.0.0.1:8000/v1 \
      --concurrency 64
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import gzip
import json
import mimetypes
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

import httpx

DEFAULT_PROMPT = (
    "There are no reference recordings. "
    "Transcribe the target conversation in its spoken language. For every speaker turn write Speaker N, "
    "its time range and the matching roster alias in parentheses if present. Keep the same number for a "
    "returning speaker. Write an English [FULL CAPTION: ...] for the speaker\u2019s audible presentation and "
    "delivery, and [SEGMENT CAPTION: ...] for each speech segment. Add word start and end times in seconds. "
    "At each vocal burst insert [VOCAL BURST: start\u2013end | English description]. Use the target timeline "
    "for all times. Transcribe the last recording only."
)

# Official NVIDIA Nemotron-3.5 generation-loop guardrail
CHAR_RUN = re.compile(r"(.)\1{20,}", re.DOTALL)
BLOCK_RUN = re.compile(r"(.{1,4096}?)\1{19,}", re.DOTALL)
AUDIO_EXTS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".opus"}


def cleanup_generation_loops(text: str) -> str:
    text = CHAR_RUN.sub(lambda m: m.group(1), text)
    return BLOCK_RUN.sub(lambda m: m.group(1), text)


def wait_for_server(base_url: str, timeout_s: int = 600) -> str:
    url = base_url.rstrip("/") + "/models"
    t0 = time.monotonic()
    last_err = ""
    while time.monotonic() - t0 < timeout_s:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = data.get("data", [])
                if models:
                    mid = models[0]["id"]
                    print(f"[vLLM] Server ready at {base_url} (model={mid}, waited {time.monotonic()-t0:.1f}s)", flush=True)
                    return mid
        except Exception as e:
            last_err = str(e)
        time.sleep(2.0)
    raise RuntimeError(f"vLLM server at {base_url} not ready after {timeout_s}s: {last_err}")


def file_to_data_url(path: Path) -> str:
    mime, _ = mimetypes.guess_type(str(path))
    if not mime:
        mime = "audio/mpeg" if path.suffix.lower() == ".mp3" else "audio/wav"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


async def annotate_one(
    client: httpx.AsyncClient,
    endpoint: str,
    model_id: str,
    audio_path: Path,
    prompt: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
    seed: int,
    sem: asyncio.Semaphore,
    max_retries: int = 3,
) -> Dict[str, Any]:
    data_url = await asyncio.to_thread(file_to_data_url, audio_path)
    payload_base = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "audio_url", "audio_url": {"url": data_url}},
                ],
            }
        ],
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": False},
        "skip_special_tokens": True,
    }

    last_err = ""
    async with sem:
        for attempt in range(max_retries):
            payload = dict(payload_base)
            if attempt > 0:
                payload["seed"] = seed + attempt * 97
                payload["repetition_penalty"] = 1.05
            try:
                resp = await client.post(endpoint, json=payload)
                resp.raise_for_status()
                obj = resp.json()
                choice = obj["choices"][0]
                raw = (choice.get("message", {}).get("content") or "").strip()
                pred = cleanup_generation_loops(raw).strip()
                n_tok = int((obj.get("usage") or {}).get("completion_tokens") or 0)
                if attempt + 1 < max_retries and (not pred or choice.get("finish_reason") == "length"):
                    last_err = f"retry_finish={choice.get('finish_reason')}"
                    continue
                return {
                    "id": audio_path.stem,
                    "audio_path": str(audio_path),
                    "gen_tokens": n_tok,
                    "hit_limit": bool(n_tok >= max_tokens - 2),
                    "prediction": pred,
                }
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                await asyncio.sleep(min(2.0 * (attempt + 1), 6.0))

    return {"id": audio_path.stem, "audio_path": str(audio_path), "gen_tokens": 0, "prediction": "", "error": last_err}


async def run(args: argparse.Namespace) -> None:
    files = sorted(p for p in args.input_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTS)
    if not files:
        raise SystemExit(f"No audio files found under {args.input_dir}")

    # Resume support
    done_ids = set()
    existing: List[Dict[str, Any]] = []
    if args.output.exists():
        opener = gzip.open if args.output.suffix == ".gz" else open
        with opener(args.output, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if not rec.get("error"):
                        done_ids.add(rec["id"])
                        existing.append(rec)

    pending = [p for p in files if p.stem not in done_ids]
    print(f"[vLLM] Found {len(files)} audio files ({len(done_ids)} resumed, {len(pending)} pending)", flush=True)
    if not pending:
        return

    model_id = wait_for_server(args.base_url, timeout_s=args.server_wait_s)
    endpoint = args.base_url.rstrip("/") + "/chat/completions"
    sem = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=max(args.concurrency + 16, 64), max_keepalive_connections=max(args.concurrency + 16, 64))
    timeout = httpx.Timeout(connect=30.0, read=600.0, write=120.0, pool=600.0)

    t0 = time.monotonic()
    results = list(existing)
    async with httpx.AsyncClient(limits=limits, timeout=timeout) as client:
        tasks = [
            asyncio.create_task(
                annotate_one(
                    client, endpoint, model_id, p, args.prompt,
                    args.temperature, args.top_p, args.max_tokens, 1000 + i, sem,
                )
            )
            for i, p in enumerate(pending)
        ]
        for idx, coro in enumerate(asyncio.as_completed(tasks), 1):
            results.append(await coro)
            if idx % 64 == 0 or idx == len(pending):
                el = max(0.01, time.monotonic() - t0)
                print(f"[vLLM] {idx}/{len(pending)} clips done ({idx/el:.2f} clips/s)", flush=True)

    results.sort(key=lambda r: r["id"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(args.output.suffix + ".tmp")
    opener = gzip.open if args.output.suffix == ".gz" else open
    with opener(tmp, "wt", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(args.output)
    n_err = sum(1 for r in results if r.get("error"))
    print(f"[vLLM] Saved {len(results)} records (errors={n_err}) to {args.output} in {time.monotonic()-t0:.1f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="High-throughput continuous-batching client for Nemotron-3.5 DoRA-128 v3 (or v2) on vLLM FP8.")
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--base-url", type=str, default="http://127.0.0.1:8000/v1")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--top-p", type=float, default=0.92)
    ap.add_argument("--max-tokens", type=int, default=1400)
    ap.add_argument("--prompt", type=str, default=DEFAULT_PROMPT)
    ap.add_argument("--server-wait-s", type=int, default=600)
    args = ap.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
