"""Default Best-Practice Pipeline for 30–60+ Minute Expressive Audio & Acoustic Scene Annotation.

5-Stage Architecture (Single Python Environment — Zero MOSS Dependency!):
  1. Expressive ASR & Annotation (`Nemotron-3.5-Transcribe-30B-A4B` + `DoRA-128 v3` default, or `v2`):
       - Processes arbitrary-length audio in 45.0 s chunks (T=0.4, top_p=0.92, no_repeat_ngram_size=28).
       - Produces spoken words, word-level `<s–e>` timestamps, `[FULL CAPTION]` speaker profiles,
         per-sentence `[SEGMENT CAPTION]` directed captions, and candidate `[VOCAL BURST]` annotations
         in one unified pass.
  2. Acoustic Vocal-Burst Verification Gate (`EarsBurstGate` / EARS-Medium):
       - Verifies every DoRA `[VOCAL BURST]` against 50 Hz EARS-Medium acoustic evidence
         (`thr_frame=0.32`, `thr_onset=0.35`, `±0.25 s` collar, `0.20 s` temporal NMS).
       - Preserves DoRA's rich context-aware descriptions while eliminating hallucinated micro-burst spam.
  3. Turn-Boundary Refinement ("The Scissors"):
       - Default (`pyannote`): Uses `pyannote/speaker-diarization-3.1` ONLY for fine-grained speech
         segmentation & non-overlapping `sole_spans` (~22 s / 30 min), discarding PyAnnote's weak clustering.
       - Alternative (`dora-split`): Pure zero-PyAnnote splitting at DoRA's own `[SEGMENT CAPTION]`
         markers and word-timestamp pauses (>= 0.70 s).
  4. Global Unknown-K Speaker Identity Across 30–60+ Minutes ("The Voice Detective"):
       - Extracts 4-Model, 3-Family `C4` embeddings (`W2V-BERT 2.0 MFA + ReDimNet-B6 + ReDimNet-M vb2+vox2+cnc + SimAM-100`)
         or lightweight 26 MB `ResNet34-LM` fallback.
       - Runs Round-4 SOTA `cluster_speakers_loobic_consensus()` (Clean Multi-View Consensus + Multi-Scale Spectral +
         Leave-One-Out vMF-BIC + Inter-Centroid Repulsion γ=4.0 + Duration-Weighted Spherical EM + Hard Cannot-Link).
       - Optionally matches discovered global clusters to an enrollment roster (`--roster`).
  5. Acoustic Scene Graph & Multi-Track Reconciliation (`laion/acoustic-scene-graph`):
       - Runs LAION's 9.05B mono Acoustic Scene Graph model (native 32 kHz `SpatialCueBranch`) on the
         full-bandwidth audio for soundscapes, SFX, music, physical acoustic regimes / distance cues
         (`close`, `room`, `distant`, `non_diegetic`), radial motion, and directed relative-loudness
         (`-3..+3`) + semantic/causal relationships.
       - Reconciles ASG speech nodes & relationships via temporal overlap onto Stage 1–4's authoritative
         DoRA-128 v3 + C4 multi-speaker timeline inside one coherent multi-track structure.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import time
from collections import Counter
from math import gcd
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .boundaries import (
    build_dora_split_turns,
    build_pyannote_turns,
    run_pyannote_segmentation,
)
from .ears_gate import BURST_TAG_RE, EarsBurstGate
from .scene_graph import (
    DEFAULT_SCENE_GRAPH_MODEL,
    build_asg_speech_turns,
    reconcile_scene_graph_with_speech,
    run_acoustic_scene_graph,
)
from .stitcher import (
    C4Embedder,
    LightweightR34Embedder,
    SR,
    cluster_speakers_loobic_consensus,
    match_clusters_to_roster,
)

DEFAULT_BASE_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B"
DEFAULT_DORA_ADAPTER = "laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3"
LEGACY_DORA_V2_ADAPTER = "laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2"

DORA_PROMPT = (
    "There are no reference recordings. "
    "Transcribe the target conversation in its spoken language. For every speaker turn write Speaker N, "
    "its time range and the matching roster alias in parentheses if present. Keep the same number for a "
    "returning speaker. Write an English [FULL CAPTION: ...] for the speaker\u2019s audible presentation and "
    "delivery, and [SEGMENT CAPTION: ...] for each speech segment. Add word start and end times in seconds. "
    "At each vocal burst insert [VOCAL BURST: start\u2013end | English description]. Use the target timeline "
    "for all times. Transcribe the last recording only."
)

TURN_HDR_RE = re.compile(r"^Speaker\s+(\d+)(?:\s*\([^)]*\))?\s*<(\d+(?:\.\d+)?)[\u2013\-](\d+(?:\.\d+)?)>", re.M)
FULL_CAP_RE = re.compile(r"\[FULL CAPTION:\s*([^\]]+)\]")
SEG_CAP_RE = re.compile(r"\[SEGMENT CAPTION:\s*([^\]]+)\]")
WORD_TS_RE = re.compile(r"([^\s<>]+)<(\d+(?:\.\d+)?)[\u2013\-](\d+(?:\.\d+)?)>")


def load_audio_16k(path: Path) -> np.ndarray:
    """Decode any audio file supported by soundfile or torchaudio to 16 kHz mono float32."""
    try:
        w, sr = sf.read(str(path), dtype="float32", always_2d=True)
        w = w.mean(axis=1)
    except RuntimeError:
        import torchaudio

        t, sr = torchaudio.load(str(path))
        w = t.float().mean(dim=0).numpy()
    if sr != SR:
        d = gcd(int(sr), SR)
        w = resample_poly(w, SR // d, int(sr) // d)
    return np.ascontiguousarray(w, dtype=np.float32)


def run_dora_chunks(
    wav16: np.ndarray,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    adapter_model: str = DEFAULT_DORA_ADAPTER,
    chunk_s: float = 45.0,
    temperature: float = 0.4,
    top_p: float = 0.92,
    no_repeat_ngram_size: int = 28,
    max_new_tokens: int = 3600,
    cache_dir: Optional[Path] = None,
) -> List[dict]:
    """Run chunked Nemotron-3.5 + DoRA-128 v3 (default) or v2 inference over arbitrary-length audio."""
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor

    try:
        from transformers import AutoModelForMultimodalLM as _AutoBaseModel
    except ImportError:
        from transformers import AutoModelForCausalLM as _AutoBaseModel

    proc = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
    load_kw: Dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": "auto",
        "trust_remote_code": True,
    }
    try:
        base = _AutoBaseModel.from_pretrained(base_model, use_kernels=False, **load_kw)
    except TypeError:
        load_kw.pop("dtype", None)
        load_kw["torch_dtype"] = torch.bfloat16
        try:
            base = _AutoBaseModel.from_pretrained(base_model, use_kernels=False, **load_kw)
        except TypeError:
            base = _AutoBaseModel.from_pretrained(base_model, **load_kw)
    try:
        base.model.language_model.set_experts_implementation("grouped_mm")
    except Exception:
        pass
    model = PeftModel.from_pretrained(base, adapter_model)
    model.eval()

    audio_dev = next(base.model.audio_tower.parameters()).device
    embed_dev = base.get_input_embeddings().weight.device

    dur_s = len(wav16) / float(SR)
    n_chunks = int(np.ceil(dur_s / chunk_s))
    chunks: List[dict] = []
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)

    try:
        for ci in range(n_chunks):
            s0 = ci * chunk_s
            e0 = min(dur_s, (ci + 1) * chunk_s)
            if e0 - s0 < 0.8:
                continue
            cache_p = (cache_dir / f"chunk_{ci:03d}.json") if cache_dir is not None else None
            if cache_p is not None and cache_p.exists():
                chunks.append(json.loads(cache_p.read_text(encoding="utf-8")))
                continue

            part = wav16[int(round(s0 * SR)) : int(round(e0 * SR))]
            msgs = [{"role": "user", "content": [{"type": "text", "text": DORA_PROMPT}, {"type": "audio"}]}]
            t0 = time.monotonic()
            with torch.inference_mode():
                t_aud, r_aud = proc._process_audio([part], return_tensors="pt", sampling_rate=SR, padding=True)
                out_aud = base.get_audio_features(
                    t_aud["input_features"].to(audio_dev),
                    t_aud["input_features_mask"].to(audio_dev),
                )
                feat = out_aud.pooler_output.to(embed_dev)
                txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                p0, p1 = txt.split(proc.audio_token)
                ids = torch.tensor([proc.tokenizer.encode(p0 + r_aud[0] + p1, add_special_tokens=False)], device=embed_dev)
                emb = base.model._embed_input_ids(ids)
                aud = feat.to(device=emb.device, dtype=emb.dtype)
                msk = base.model.get_placeholder_mask(ids, emb, aud)
                inputs_embeds = emb.masked_scatter(msk, aud)
                attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=embed_dev)

                gen = model.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attn_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=(temperature > 0.0),
                    temperature=max(temperature, 1e-5),
                    top_p=top_p,
                    no_repeat_ngram_size=no_repeat_ngram_size,
                    pad_token_id=proc.tokenizer.eos_token_id,
                )
                pred = proc.tokenizer.decode(gen[0], skip_special_tokens=True).strip()

            rec = {
                "chunk_idx": ci,
                "chunk_start_s": round(s0, 3),
                "chunk_end_s": round(e0, 3),
                "audio_s": round(e0 - s0, 3),
                "generated_tokens": int(gen.shape[1]),
                "hit_limit": bool(gen.shape[1] >= max_new_tokens - 2),
                "wall_s": round(time.monotonic() - t0, 2),
                "prediction": pred,
            }
            if cache_p is not None:
                cache_p.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
            chunks.append(rec)
    finally:
        # Free Nemotron-3.5 VRAM cleanly before downstream EARS / PyAnnote / C4 / Stage 5 Scene Graph
        del model, base, proc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return chunks


def parse_dora_chunk_details(chunk: dict, prediction_override: Optional[str] = None) -> Dict[str, List[dict]]:
    """Extract global-timeline words, segment captions, full captions & vocal bursts from a DoRA chunk."""
    pred = prediction_override if prediction_override is not None else chunk.get("prediction", "")
    off = float(chunk.get("chunk_start_s", 0.0))
    end_hint = float(chunk.get("chunk_end_s", 0.0))
    cdur = float(chunk.get("audio_s") or (max(0.0, end_hint - off) if end_hint > off else 45.0))

    words: List[dict] = []
    seg_captions: List[dict] = []
    full_captions: List[dict] = []
    bursts: List[dict] = []

    headers = list(TURN_HDR_RE.finditer(pred))
    blocks = []
    if headers:
        for hi, hm in enumerate(headers):
            b0 = hm.end()
            b1 = headers[hi + 1].start() if hi + 1 < len(headers) else len(pred)
            t_s = max(0.0, min(cdur, float(hm.group(2))))
            t_e = max(t_s, min(cdur, float(hm.group(3))))
            blocks.append((t_s, t_e, pred[b0:b1]))
    else:
        blocks.append((0.0, cdur, pred))

    for t_s, t_e, body in blocks:
        for fm in FULL_CAP_RE.finditer(body):
            full_captions.append(
                {"start_s": round(off + t_s, 3), "end_s": round(off + t_e, 3), "caption": fm.group(1).strip()}
            )
        for bm in BURST_TAG_RE.finditer(body):
            bs = max(0.0, min(cdur, float(bm.group(1))))
            be = max(bs, min(cdur, float(bm.group(2))))
            bursts.append(
                {
                    "start_s": round(off + bs, 3),
                    "end_s": round(off + be, 3),
                    "description": bm.group(3).strip(),
                }
            )

        # Split by [SEGMENT CAPTION: ...] to attach each segment caption to its exact word span
        seg_matches = list(SEG_CAP_RE.finditer(body))
        block_words: List[dict] = []
        if seg_matches:
            # Preserve any words emitted BEFORE the first [SEGMENT CAPTION: ...]
            for wm in WORD_TS_RE.finditer(body[: seg_matches[0].start()]):
                ws = max(0.0, min(cdur, float(wm.group(2))))
                we = max(ws, min(cdur, float(wm.group(3))))
                w_obj = {"word": wm.group(1), "start_s": round(off + ws, 3), "end_s": round(off + we, 3)}
                words.append(w_obj)
                block_words.append(w_obj)
            for si, sm in enumerate(seg_matches):
                seg_text = sm.group(1).strip()
                span_start = sm.end()
                span_end = seg_matches[si + 1].start() if si + 1 < len(seg_matches) else len(body)
                seg_body = body[span_start:span_end]
                seg_words = []
                for wm in WORD_TS_RE.finditer(seg_body):
                    ws = max(0.0, min(cdur, float(wm.group(2))))
                    we = max(ws, min(cdur, float(wm.group(3))))
                    w_obj = {"word": wm.group(1), "start_s": round(off + ws, 3), "end_s": round(off + we, 3)}
                    words.append(w_obj)
                    seg_words.append(w_obj)
                    block_words.append(w_obj)
                if seg_words:
                    seg_captions.append(
                        {
                            "start_s": seg_words[0]["start_s"],
                            "end_s": seg_words[-1]["end_s"],
                            "caption": seg_text,
                            "_words": seg_words,
                        }
                    )
        else:
            for wm in WORD_TS_RE.finditer(body):
                ws = max(0.0, min(cdur, float(wm.group(2))))
                we = max(ws, min(cdur, float(wm.group(3))))
                w_obj = {"word": wm.group(1), "start_s": round(off + ws, 3), "end_s": round(off + we, 3)}
                words.append(w_obj)
                block_words.append(w_obj)

        for fc in full_captions[len(full_captions) - len(list(FULL_CAP_RE.finditer(body))) :]:
            fc["_words"] = block_words

    words.sort(key=lambda x: (x["start_s"], x["end_s"]))
    seg_captions.sort(key=lambda x: (x["start_s"], x["end_s"]))
    bursts.sort(key=lambda x: (x["start_s"], x["end_s"]))
    return {"words": words, "seg_captions": seg_captions, "full_captions": full_captions, "bursts": bursts}


def _assign_interval_to_speaker(s: float, e: float, turns: List[dict], global_ids: np.ndarray) -> Tuple[int, Optional[int]]:
    """Assign a word/event interval `[s, e]` to the best overlapping refined turn & global speaker ID."""
    mid = 0.5 * (s + e)
    best_ti = None
    best_ov = 0.0
    for ti, t in enumerate(turns):
        inter = min(e, t["end_s"]) - max(s, t["start_s"])
        if inter > best_ov:
            best_ov = inter
            best_ti = ti
    if best_ti is not None:
        return int(global_ids[best_ti]), best_ti

    # Nearest turn within 1.5 s tolerance (handles slight ASR vs segmentation timestamp offsets)
    best_dist = 1.5
    for ti, t in enumerate(turns):
        dist = 0.0 if (t["start_s"] <= mid <= t["end_s"]) else min(abs(mid - t["start_s"]), abs(mid - t["end_s"]))
        if dist < best_dist:
            best_dist = dist
            best_ti = ti
    if best_ti is not None:
        return int(global_ids[best_ti]), best_ti
    return 0, None


def assemble_v2_annotation(
    chunks: List[dict],
    refined_turns: List[dict],
    global_ids: np.ndarray,
    *,
    gated_predictions: Optional[List[str]] = None,
    ears_stats: Optional[List[dict]] = None,
    speaker_map: Optional[Dict[int, Dict[str, object]]] = None,
    scene_graph: Optional[Dict[str, Any]] = None,
    scene_graph_model: str = DEFAULT_SCENE_GRAPH_MODEL,
    duration_s: float = 0.0,
    metadata: Optional[dict] = None,
) -> dict:
    """Unify DoRA-v3/v2 words, directed captions, speaker profiles & EARS-verified bursts with
    refined global speakers and (optionally) Stage 5 Acoustic Scene Graph soundscapes & relations."""
    all_words: List[dict] = []
    all_seg_caps: List[dict] = []
    all_full_caps: List[dict] = []
    all_bursts: List[dict] = []

    for ci, ch in enumerate(chunks):
        override = gated_predictions[ci] if gated_predictions is not None else None
        parsed = parse_dora_chunk_details(ch, prediction_override=override)
        all_words.extend(parsed["words"])
        all_seg_caps.extend(parsed["seg_captions"])
        all_full_caps.extend(parsed["full_captions"])
        all_bursts.extend(parsed["bursts"])

    def spk_label(gid: int) -> str:
        if gid <= 0:
            return "Unattributed"
        if speaker_map and gid in speaker_map:
            return str(speaker_map[gid]["label"])
        return f"Speaker {gid}"

    # Assign every word & burst to its refined global speaker
    for w in all_words:
        gid, _ = _assign_interval_to_speaker(w["start_s"], w["end_s"], refined_turns, global_ids)
        w["speaker_id"] = gid
        w["speaker"] = spk_label(gid)

    # Infer each segment/full caption's speaker ownership from its own words so overlapping
    # turns of different speakers NEVER bleed directed emotion captions across speakers.
    for cap_list in (all_seg_caps, all_full_caps):
        for cap_obj in cap_list:
            cwords = cap_obj.pop("_words", None) or []
            s_votes = Counter(int(cw.get("speaker_id") or 0) for cw in cwords if int(cw.get("speaker_id") or 0) > 0)
            cap_obj["speaker_id"] = s_votes.most_common(1)[0][0] if s_votes else 0

    for b in all_bursts:
        gid, _ = _assign_interval_to_speaker(b["start_s"], b["end_s"], refined_turns, global_ids)
        b["speaker_id"] = gid
        b["speaker"] = spk_label(gid)

    # Group consecutive words PER global speaker into clean readable turns so overlapping
    # speakers produce coherent parallel turns instead of shredded 1-word micro-turns.
    per_spk_turns: Dict[int, List[dict]] = {}
    for w in all_words:
        sid = int(w["speaker_id"])
        bucket = per_spk_turns.setdefault(sid, [])
        if (
            bucket
            and (w["start_s"] - bucket[-1]["end_s"]) <= 2.5
            and (w["end_s"] - bucket[-1]["start_s"]) <= 35.0
        ):
            bucket[-1]["end_s"] = max(bucket[-1]["end_s"], w["end_s"])
            bucket[-1]["words"].append(w)
        else:
            bucket.append(
                {
                    "speaker_id": sid,
                    "speaker": w["speaker"],
                    "start_s": w["start_s"],
                    "end_s": w["end_s"],
                    "words": [w],
                }
            )
    merged_turns: List[dict] = [t for bucket in per_spk_turns.values() for t in bucket]
    merged_turns.sort(key=lambda x: (x["start_s"], x["end_s"], x["speaker_id"]))
    for ti, mt in enumerate(merged_turns):
        mt["turn_idx"] = ti

    # Attach overlapping segment captions, voice captions & EARS-verified bursts to each merged turn
    # Assign each burst cleanly to its single best matching turn (within ±0.6s margin, matching speaker)
    turn_bursts: Dict[int, List[dict]] = {mt["turn_idx"]: [] for mt in merged_turns}
    for b in all_bursts:
        bmid = 0.5 * (b["start_s"] + b["end_s"])
        best_ti = None
        best_dist = 0.75
        for mt in merged_turns:
            if b["speaker_id"] not in (0, mt["speaker_id"]):
                continue
            s0, e0 = mt["start_s"], mt["end_s"]
            dist = 0.0 if (s0 <= bmid <= e0) else min(abs(bmid - s0), abs(bmid - e0))
            if dist < best_dist:
                best_dist = dist
                best_ti = mt["turn_idx"]
        if best_ti is not None:
            turn_bursts[best_ti].append(
                {"start_s": b["start_s"], "end_s": b["end_s"], "description": b["description"]}
            )

    inline_lines: List[str] = []
    for mt in merged_turns:
        s0, e0 = mt["start_s"], mt["end_s"]
        mt_gid = int(mt["speaker_id"])
        mt["text"] = " ".join(w["word"] for w in mt["words"])
        # Best overlapping segment / directed captions (speaker-guarded so overlapping speakers never bleed)
        sc_objs = [
            c
            for c in all_seg_caps
            if min(e0, c["end_s"]) - max(s0, c["start_s"]) > 0.15
            and (mt_gid == 0 or c.get("speaker_id", 0) in (0, mt_gid))
        ]
        if not sc_objs:
            # Fallback only when a turn is fully contained inside a single caption with zero speaker-matched hits
            sc_objs = [
                c
                for c in all_seg_caps
                if min(e0, c["end_s"]) - max(s0, c["start_s"]) >= max(0.25, 0.5 * max(0.1, e0 - s0))
            ]
        mt["segment_captions"] = list(dict.fromkeys(c["caption"] for c in sc_objs))
        mt["directed_captions"] = [
            {"start_s": c["start_s"], "end_s": c["end_s"], "caption": c["caption"]}
            for c in sc_objs
        ]
        # Rank overlapping [FULL CAPTION] voice/paragraph profiles by overlap duration (preferring same speaker)
        fc_same = sorted(
            (
                (min(e0, c["end_s"]) - max(s0, c["start_s"]), c["caption"])
                for c in all_full_caps
                if min(e0, c["end_s"]) - max(s0, c["start_s"]) > 0.25
                and (mt_gid == 0 or c.get("speaker_id", 0) in (0, mt_gid))
            ),
            key=lambda x: x[0],
            reverse=True,
        )
        fc_ranked = fc_same or sorted(
            (
                (min(e0, c["end_s"]) - max(s0, c["start_s"]), c["caption"])
                for c in all_full_caps
                if min(e0, c["end_s"]) - max(s0, c["start_s"]) > 0.25
            ),
            key=lambda x: x[0],
            reverse=True,
        )
        mt["voice_caption"] = fc_ranked[0][1] if fc_ranked else ""
        mt["bursts"] = turn_bursts[mt["turn_idx"]]

        # Build clean inline script block
        hdr = f"{mt['speaker']} <{s0:.2f}–{e0:.2f}>"
        body_parts = [hdr]
        if mt["segment_captions"]:
            body_parts.append(f"  [EMOTION/DELIVERY: {' | '.join(mt['segment_captions'][:2])}]")
        for b in mt["bursts"]:
            body_parts.append(f"  [VOCAL BURST: {b['start_s']:.2f}–{b['end_s']:.2f} | {b['description']}]")
        body_parts.append(f"  {mt['text']}")
        inline_lines.append("\n".join(body_parts))

    # Summary stats
    n_raw_b = sum(s.get("n_raw_bursts", 0) for s in (ears_stats or []))
    n_kept_b = sum(s.get("n_kept_bursts", 0) for s in (ears_stats or []))
    n_drop_b = sum(s.get("n_dropped_bursts", 0) for s in (ears_stats or []))
    spk_counts = Counter(int(x) for x in global_ids if int(x) > 0)

    speech_result = {
        "pipeline_version": "v3-dora3-ears-pyaseg-c4",
        "duration_s": round(duration_s, 3),
        "n_speakers": len(spk_counts),
        "n_turns": len(merged_turns),
        "n_words": len(all_words),
        "n_verified_bursts": len(all_bursts),
        "ears_gate_summary": {
            "enabled": ears_stats is not None,
            "raw_bursts": n_raw_b,
            "kept_bursts": n_kept_b,
            "dropped_bursts": n_drop_b,
        },
        "speakers": [
            {
                "speaker_id": cid,
                "label": spk_label(cid),
                "n_refined_segments": spk_counts[cid],
                "matched_roster": bool(speaker_map and cid in speaker_map and speaker_map[cid].get("matched")),
                "roster_score": (speaker_map[cid].get("score") if speaker_map and cid in speaker_map else None),
            }
            for cid in sorted(spk_counts.keys())
        ],
        "refined_diarization": [
            {
                "start_s": round(float(t["start_s"]), 3),
                "end_s": round(float(t["end_s"]), 3),
                "speaker_id": int(gid),
                "speaker": spk_label(int(gid)),
                "sole_spans": t.get("sole_spans", []),
            }
            for t, gid in zip(refined_turns, global_ids)
        ],
        "turns": [
            {
                "turn_idx": mt["turn_idx"],
                "speaker_id": mt["speaker_id"],
                "speaker": mt["speaker"],
                "start_s": mt["start_s"],
                "end_s": mt["end_s"],
                "text": mt["text"],
                "segment_captions": mt["segment_captions"],
                "directed_captions": mt["directed_captions"],
                "voice_caption": mt["voice_caption"],
                "bursts": mt["bursts"],
            }
            for mt in merged_turns
        ],
        "events": all_bursts,
        "words": all_words,
        "inline": "\n\n".join(inline_lines),
        "metadata": metadata or {},
    }
    return reconcile_scene_graph_with_speech(
        speech_result,
        scene_graph,
        scene_graph_model=scene_graph_model,
    )


def run_v2_cli(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(
        prog="voice-annotate",
        description=(
            "Universal Voice & Acoustic Scene Annotation Pipeline "
            "(Default: Nemotron-3.5 DoRA-128 v3 + EARS-Medium Gate + PyAnnote 3.1 Boundaries "
            "+ Round-4 C4 Speaker Ensemble + LAION Acoustic Scene Graph)"
        ),
    )
    p.add_argument("--audio", type=Path, required=True, help="Input audio file (FLAC/WAV/MP3, any length up to 60+ min)")
    p.add_argument("--out", type=Path, required=True, help="Output directory for JSON + readable transcript")
    p.add_argument("--models-dir", type=Path, default=Path("weights"), help="Directory prepared by `scripts/fetch_models.py` (for C4 & EARS)")
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Base Nemotron-3.5 model ID or local path")
    p.add_argument(
        "--adapter",
        default=DEFAULT_DORA_ADAPTER,
        help=f"Expressive DoRA adapter ID or local path (default: {DEFAULT_DORA_ADAPTER}; v2 also supported via {LEGACY_DORA_V2_ADAPTER})",
    )
    p.add_argument("--boundary-mode", choices=["pyannote", "dora-split"], default="pyannote", help="Turn-boundary refinement mode (default: pyannote)")
    p.add_argument("--embedder", choices=["c4", "r34"], default="c4", help="Speaker embedder: `c4` (4-model SOTA) or `r34` (26 MB lightweight)")
    p.add_argument("--no-ears-gate", action="store_true", help="Disable EARS-Medium acoustic vocal-burst verification gate")
    p.add_argument("--ears-dir", type=Path, default=None, help="Optional local path to laion/humaneness-ears-base-medium")
    p.add_argument("--roster", type=Path, default=None, help="Optional JSON mapping {\"SpeakerName\": \"path/to/ref.wav\"} for enrollment matching")
    p.add_argument("--chunks-dir", type=Path, default=None, help="Optional directory of precomputed chunk_*.json files to skip ASR")
    p.add_argument("--pyannote-json", type=Path, default=None, help="Optional precomputed PyAnnote segments JSON")
    p.add_argument("--chunk-s", type=float, default=45.0, help="ASR chunk length in seconds (default: 45.0)")
    p.add_argument("--temperature", type=float, default=0.4, help="DoRA decoding temperature (default: 0.4)")
    p.add_argument("--top-p", type=float, default=0.92, help="DoRA decoding top_p (default: 0.92, recommended for DoRA-128 v3)")
    p.add_argument("--no-repeat-ngram-size", type=int, default=28, help="Loop guard n-gram size (default: 28)")
    p.add_argument("--device", default="cuda:0", help="CUDA device for EARS, PyAnnote, C4 & Scene Graph (default: cuda:0)")

    # Stage 5: Acoustic Scene Graph (`laion/acoustic-scene-graph`) for SFX, music, distance & relationships
    p.add_argument(
        "--no-scene-graph",
        action="store_true",
        help="Disable Stage 5 Acoustic Scene Graph (`laion/acoustic-scene-graph`) for speech-only annotation",
    )
    p.add_argument(
        "--scene-graph-model",
        default=DEFAULT_SCENE_GRAPH_MODEL,
        help=f"Acoustic Scene Graph model ID or local path (default: {DEFAULT_SCENE_GRAPH_MODEL})",
    )
    p.add_argument(
        "--scene-graph-mode",
        choices=["scene_graph", "hierarchical"],
        default="scene_graph",
        help="Acoustic Scene Graph output mode: `scene_graph` (events + regimes + relations) or `hierarchical` (+ scene summary)",
    )
    p.add_argument(
        "--scene-graph-device",
        default=None,
        help="Device for Stage 5 Acoustic Scene Graph (`cuda:0` or `cpu`; defaults to --device)",
    )
    p.add_argument(
        "--scene-graph-endpoint",
        default=None,
        help="Optional remote SGLang/vLLM endpoint URL for Stage 5 Acoustic Scene Graph (avoids loading local 9B weights)",
    )
    p.add_argument(
        "--scene-graph-json",
        type=Path,
        default=None,
        help="Optional precomputed `laion/acoustic-scene-graph` JSON file to reconcile onto Stage 1–4 speech turns",
    )
    p.add_argument(
        "--scene-graph-standalone",
        action="store_true",
        help="Run Acoustic Scene Graph without injecting Stage 1–4 `speech_turns` (pure overlap reconciliation)",
    )
    a = p.parse_args(argv)

    a.out.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    wav16 = load_audio_16k(a.audio)
    dur_s = len(wav16) / float(SR)

    # Stage 1: Chunked Expressive ASR (Nemotron-3.5 + DoRA-128 v3 default)
    if a.chunks_dir is not None:
        chunks = [json.loads(fp.read_text(encoding="utf-8")) for fp in sorted(a.chunks_dir.glob("chunk_*.json"))]
    else:
        chunks = run_dora_chunks(
            wav16,
            base_model=a.base_model,
            adapter_model=a.adapter,
            chunk_s=a.chunk_s,
            temperature=a.temperature,
            top_p=a.top_p,
            no_repeat_ngram_size=a.no_repeat_ngram_size,
            cache_dir=a.out / "dora_chunks",
        )

    # Stage 2: EARS-Medium Acoustic Vocal-Burst Verification Gate
    gated_preds: Optional[List[str]] = None
    ears_stats: Optional[List[dict]] = None
    if not a.no_ears_gate:
        ears_dir = a.ears_dir if a.ears_dir is not None else ((a.models_dir / "ears") if (a.models_dir / "ears").is_dir() else None)
        gate = EarsBurstGate(ears_dir=ears_dir, device=a.device)
        gated_preds, ears_stats = [], []
        for ch in chunks:
            s0 = int(round(float(ch["chunk_start_s"]) * SR))
            e0 = int(round(float(ch["chunk_end_s"]) * SR))
            cleaned, st = gate.gate_prediction(ch["prediction"], wav16[s0:e0])
            gated_preds.append(cleaned)
            ears_stats.append(st)
        del gate
        gc.collect()

    # Stage 3 & 4: Turn-Boundary Refinement ("Scissors") + Round-4 Speaker Ensemble ("Voice Detective")
    embedder = (
        C4Embedder(models_dir=a.models_dir, device=a.device)
        if a.embedder == "c4"
        else LightweightR34Embedder(device=a.device)
    )
    if a.boundary_mode == "pyannote":
        if a.pyannote_json is not None:
            raw_segs = json.loads(a.pyannote_json.read_text(encoding="utf-8"))["segments"]
        else:
            raw_segs = run_pyannote_segmentation(a.audio, device=a.device)
        refined_turns, embs, crop_durs = build_pyannote_turns(raw_segs, wav16, embedder)
    else:
        refined_turns, embs, crop_durs = build_dora_split_turns(chunks, wav16, embedder)

    speaker_map = None
    if len(refined_turns) == 0:
        global_ids = np.zeros(0, dtype=int)
    else:
        starts = np.asarray([t["start_s"] for t in refined_turns], dtype=np.float32)
        ends = np.asarray([t["end_s"] for t in refined_turns], dtype=np.float32)
        n_scale = max(1.0, len(refined_turns) / 170.0)
        global_ids = cluster_speakers_loobic_consensus(
            embs, starts, ends, crop_durs=crop_durs, pen_k=0.05 * n_scale, tau_rep=0.55, gamma_rep=4.0
        )

        # Optional Roster Enrollment Matching
        if a.roster is not None:
            roster_cfg = json.loads(a.roster.read_text(encoding="utf-8"))
            roster_embs = {}
            for alias, ref_p in roster_cfg.items():
                rp = Path(ref_p)
                if not rp.is_file() and (a.roster.parent / rp).is_file():
                    rp = a.roster.parent / rp
                rw = load_audio_16k(rp)
                roster_embs[alias] = embedder.embed_crop(rw) if hasattr(embedder, "embed_crop") else {"r34": embedder.embed(rw)}
            speaker_map = match_clusters_to_roster(embs, global_ids, crop_durs, roster_embs)

    del embedder
    gc.collect()

    # Preliminary speech-only assembly so Stage 5 can condition directly on globally diarized turns
    base_meta = {
        "audio": str(a.audio),
        "base_model": a.base_model,
        "adapter": a.adapter,
        "boundary_mode": a.boundary_mode,
        "embedder": a.embedder,
        "temperature": a.temperature,
        "top_p": a.top_p,
        "no_repeat_ngram_size": a.no_repeat_ngram_size,
        "scene_graph_enabled": not a.no_scene_graph,
        "scene_graph_model": None if a.no_scene_graph else a.scene_graph_model,
        "scene_graph_mode": None if a.no_scene_graph else a.scene_graph_mode,
    }
    speech_only = assemble_v2_annotation(
        chunks,
        refined_turns,
        global_ids,
        gated_predictions=gated_preds,
        ears_stats=ears_stats,
        speaker_map=speaker_map,
        scene_graph=None,
        duration_s=dur_s,
        metadata=base_meta,
    )

    # Stage 5: Acoustic Scene Graph (`laion/acoustic-scene-graph`) on native full-bandwidth audio
    scene_graph_raw: Optional[Dict[str, Any]] = None
    if not a.no_scene_graph:
        if a.scene_graph_json is not None:
            scene_graph_raw = json.loads(a.scene_graph_json.read_text(encoding="utf-8"))
        else:
            injected_turns = None if a.scene_graph_standalone else build_asg_speech_turns(speech_only)
            scene_graph_raw = run_acoustic_scene_graph(
                a.audio,
                model_id=a.scene_graph_model,
                mode=a.scene_graph_mode,
                speech_turns=injected_turns,
                device=a.scene_graph_device or a.device,
                endpoint=a.scene_graph_endpoint,
            )
            raw_asg_path = a.out / f"{a.audio.stem}_scene_graph_raw.json"
            raw_asg_path.write_text(json.dumps(scene_graph_raw, indent=2, ensure_ascii=False), encoding="utf-8")

    # Unified Multi-Track Timeline + Scene Graph Reconciliation
    result = reconcile_scene_graph_with_speech(
        speech_only,
        scene_graph_raw,
        scene_graph_model=a.scene_graph_model,
    )
    result["metadata"]["wall_s"] = round(time.monotonic() - t_start, 2)

    out_json = a.out / f"{a.audio.stem}_annotated.json"
    out_txt = a.out / f"{a.audio.stem}_transcript.txt"
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    out_txt.write_text(result["inline"] + "\n", encoding="utf-8")
    sg_sum = result.get("scene_graph_summary") or {}
    print(
        json.dumps(
            {
                "output_json": str(out_json),
                "output_txt": str(out_txt),
                "adapter": a.adapter,
                "duration_s": result["duration_s"],
                "n_speakers": result["n_speakers"],
                "n_turns": result["n_turns"],
                "n_words": result["n_words"],
                "n_verified_bursts": result["n_verified_bursts"],
                "n_sfx": sg_sum.get("n_sfx", 0),
                "n_music": sg_sum.get("n_music", 0),
                "n_relations": sg_sum.get("n_relations_reconciled", 0),
                "wall_s": result["metadata"]["wall_s"],
            },
            indent=2,
        ),
        flush=True,
    )
