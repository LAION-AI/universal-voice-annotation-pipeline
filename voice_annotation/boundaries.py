"""Turn-Boundary Refinement ("The Scissors") for Long-Form 30–60+ Minute Audio.

Provides two validated End-to-End boundary strategies (ZERO oracle boundaries):
  1. `pyannote` (Default — 77.3% Test GT-Turn / 47.9% Non-Ov DER on LongDiarBench-30m):
       - Runs `pyannote/speaker-diarization-3.1` ONLY for fine-grained speech segmentation
         and non-overlapping `sole_spans` (~22 s per 30-min track on RTX 3090).
       - Discards PyAnnote's weak dry-meeting clustering!
       - Merges consecutive same-PyA-label fragments (gap <= 1.0 s, span <= 16 s) and
         consolidates adjacent same-speaker over-splits using C4 cosine >= 0.42 (gap <= 1.2 s).
  2. `dora-split` (100% Pure Zero-PyAnnote Alternative — 71.7% Test GT-Turn / 58.3% DER):
       - Splits DoRA-v3 / v2's 45 s chunk outputs at DoRA's OWN `[SEGMENT CAPTION]` boundaries
         and word-timestamp pauses (>= 0.70 s).
       - Extracts strictly non-overlapping `sole_spans` (>= 0.55 s) and merges adjacent
         same-speaker phrases via unsupervised C4 cosine >= 0.36.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from .stitcher import C4_WEIGHTS, SR, _l2_norm

WORD_TS_RE = re.compile(r"([^\s<>]+)<(\d+(?:\.\d+)?)[\u2013\-](\d+(?:\.\d+)?)>")
SEG_CAP_RE = re.compile(r"\[SEGMENT CAPTION:[^\]]*\]")
TURN_HDR_RE = re.compile(r"^Speaker\s+(\d+)(?:\s*\([^)]*\))?\s*<(\d+(?:\.\d+)?)[\u2013\-](\d+(?:\.\d+)?)>", re.M)


def compute_pred_sole_spans(turns: List[dict]) -> List[dict]:
    """Compute strictly non-overlapping `sole_spans` from predicted turn intervals."""
    out: List[dict] = []
    n = len(turns)
    for i, t in enumerate(turns):
        s0, e0 = float(t["start_s"]), float(t["end_s"])
        if e0 <= s0 + 0.05:
            continue
        others = sorted(
            (max(s0, float(turns[j]["start_s"])), min(e0, float(turns[j]["end_s"])))
            for j in range(n)
            if j != i and float(turns[j]["end_s"]) > s0 and float(turns[j]["start_s"]) < e0
        )
        cur = s0
        sole: List[Tuple[float, float]] = []
        for os0, oe0 in others:
            if os0 > cur + 0.02:
                sole.append((round(cur, 3), round(os0, 3)))
            cur = max(cur, oe0)
        if e0 > cur + 0.02:
            sole.append((round(cur, 3), round(e0, 3)))
        sole_dur = sum(b - a for a, b in sole)
        longest_sole = max((b - a for a, b in sole), default=0.0)
        nt = dict(t)
        nt["sole_spans"] = sole
        nt["sole_dur_s"] = round(sole_dur, 3)
        nt["longest_sole_s"] = round(longest_sole, 3)
        nt["has_pred_overlap"] = len(others) > 0
        out.append(nt)
    return out


def extract_crop_from_turn(wav16: np.ndarray, turn: dict, max_s: float = 12.0) -> Tuple[np.ndarray, float]:
    """Extract the longest contiguous uncontested `sole_span` crop (up to `max_s` seconds)."""
    spans = turn.get("sole_spans") or [(turn["start_s"], turn["end_s"])]
    lo, hi = max(spans, key=lambda x: x[1] - x[0])
    if hi - lo > max_s:
        mid = 0.5 * (lo + hi)
        lo, hi = mid - 0.5 * max_s, mid + 0.5 * max_s
    s0 = max(0, int(round(lo * SR)))
    e0 = min(len(wav16), int(round(hi * SR)))
    crop = wav16[s0:e0]
    return crop.astype(np.float32), max(0.25, len(crop) / float(SR))


def run_pyannote_segmentation(
    audio_path: Path,
    hf_token: Optional[str] = None,
    device: str = "cuda:0",
) -> List[dict]:
    """Run `pyannote/speaker-diarization-3.1` to obtain fine-grained speech segments."""
    import torch
    from pyannote.audio import Pipeline

    tok = hf_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    try:
        pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", token=tok)
    except TypeError:
        pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1", use_auth_token=tok)
    pipe.to(torch.device(device))
    diar = pipe(str(audio_path))
    segs = []
    for turn, _, speaker in diar.itertracks(yield_label=True):
        if turn.end > turn.start + 0.05:
            segs.append({"start": round(float(turn.start), 3), "end": round(float(turn.end), 3), "speaker": str(speaker)})
    segs.sort(key=lambda x: (x["start"], x["end"]))
    return segs


def _embed_turns(turns: List[dict], wav16: np.ndarray, embedder) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    if not turns:
        return {}, np.zeros(0, dtype=np.float32)
    if hasattr(embedder, "embed_crop"):
        ebuf: Dict[str, List[np.ndarray]] = {}
        durs: List[float] = []
        for t in turns:
            c, d = extract_crop_from_turn(wav16, t, max_s=12.0)
            ev = embedder.embed_crop(c)
            for k, v in ev.items():
                ebuf.setdefault(k, []).append(v)
            durs.append(d)
        return {k: np.stack(v, axis=0) for k, v in ebuf.items()}, np.asarray(durs, dtype=np.float32)

    # Lightweight single-branch fallback (`LightweightR34Embedder`)
    vecs, durs = [], []
    for t in turns:
        c, d = extract_crop_from_turn(wav16, t, max_s=12.0)
        vecs.append(embedder.embed(c))
        durs.append(d)
    return {"r34": np.stack(vecs, axis=0)}, np.asarray(durs, dtype=np.float32)


def _consolidate_adjacent(
    turns: List[dict],
    embs: Dict[str, np.ndarray],
    wav16: np.ndarray,
    embedder,
    *,
    gap_thr: float,
    cos_thr: float,
    max_span_s: float = 16.0,
) -> Tuple[List[dict], Dict[str, np.ndarray], np.ndarray]:
    if len(turns) <= 1:
        durs = np.asarray([max(0.35, float(t.get("sole_dur_s", t["end_s"] - t["start_s"]))) for t in turns], dtype=np.float32)
        return turns, embs, durs

    branches = sorted(embs.keys())
    weights = [C4_WEIGHTS.get(b, 1.0) for b in branches]
    wsum = sum(weights)
    U = {}
    for b in branches:
        x = _l2_norm(embs[b].astype(np.float64))
        U[b] = _l2_norm(x - x.mean(axis=0, keepdims=True))

    groups: List[List[int]] = [[0]]
    for i in range(1, len(turns)):
        pg = groups[-1]
        gap = turns[i]["start_s"] - turns[pg[-1]]["end_s"]
        span = turns[i]["end_s"] - turns[pg[0]]["start_s"]
        if gap <= gap_thr and span <= max_span_s:
            sim = float(sum((w / wsum) * float(U[b][pg[-1]] @ U[b][i]) for b, w in zip(branches, weights)))
            if sim >= cos_thr:
                pg.append(i)
                continue
        groups.append([i])

    out_turns: List[dict] = []
    out_ebuf: Dict[str, List[np.ndarray]] = {b: [] for b in branches}
    out_durs: List[float] = []
    for g in groups:
        if len(g) == 1:
            idx = g[0]
            out_turns.append(turns[idx])
            for b in branches:
                out_ebuf[b].append(embs[b][idx])
            out_durs.append(max(0.35, float(turns[idx]["sole_dur_s"])))
        else:
            sole_all = []
            for idx in g:
                sole_all.extend(turns[idx]["sole_spans"])
            nt = {
                "start_s": turns[g[0]]["start_s"],
                "end_s": turns[g[-1]]["end_s"],
                "local_spk": turns[g[0]].get("local_spk", "0"),
                "sole_spans": sole_all,
                "sole_dur_s": round(sum(b - a for a, b in sole_all), 3),
            }
            out_turns.append(nt)
            s_lo, s_hi = float(nt["start_s"]), float(nt["end_s"])
            if s_hi - s_lo > 12.0:
                mid = 0.5 * (s_lo + s_hi)
                s_lo, s_hi = mid - 6.0, mid + 6.0
            crop = wav16[max(0, int(round(s_lo * SR))) : min(len(wav16), int(round(s_hi * SR)))].astype(np.float32)
            if hasattr(embedder, "embed_crop"):
                ev = embedder.embed_crop(crop)
            else:
                ev = {"r34": embedder.embed(crop)}
            for b in branches:
                out_ebuf[b].append(ev[b])
            out_durs.append(max(0.35, len(crop) / float(SR)))

    return out_turns, {b: np.stack(v, axis=0) for b, v in out_ebuf.items()}, np.asarray(out_durs, dtype=np.float32)


def build_pyannote_turns(
    raw_segments: List[dict],
    wav16: np.ndarray,
    embedder,
    *,
    min_sole_s: float = 0.35,
    same_label_gap_s: float = 1.00,
    cos_merge_thr: float = 0.42,
) -> Tuple[List[dict], Dict[str, np.ndarray], np.ndarray]:
    """Convert raw PyAnnote 3.1 segments into clean non-overlapping turns + C4 embeddings."""
    merged: List[dict] = []
    for s in sorted(raw_segments, key=lambda x: (x["start"], x["end"])):
        st, en, sp = float(s["start"]), float(s["end"]), str(s["speaker"])
        if merged and merged[-1]["local_spk"] == sp and st - merged[-1]["end_s"] <= same_label_gap_s and (en - merged[-1]["start_s"]) <= 16.0:
            merged[-1]["end_s"] = max(merged[-1]["end_s"], en)
        else:
            merged.append({"start_s": st, "end_s": en, "local_spk": sp})
    turns = [t for t in compute_pred_sole_spans(merged) if t["sole_dur_s"] >= min_sole_s]
    if not turns:
        return [], {}, np.zeros(0, dtype=np.float32)
    embs, _ = _embed_turns(turns, wav16, embedder)
    return _consolidate_adjacent(turns, embs, wav16, embedder, gap_thr=1.20, cos_thr=cos_merge_thr, max_span_s=16.0)


def extract_dora_atomic_phrases(chunk: dict, pause_thr: float = 0.70, min_dur: float = 0.65) -> List[dict]:
    """Split a DoRA-v3/v2 chunk into clean single-speaker candidate phrases at `[SEGMENT CAPTION]`
    markers and word-timestamp pauses (`>= pause_thr`), with zero external VAD."""
    pred = chunk.get("prediction", "")
    off = float(chunk.get("chunk_start_s", 0.0))
    end_hint = float(chunk.get("chunk_end_s", 0.0))
    cdur = float(chunk.get("audio_s") or (max(0.0, end_hint - off) if end_hint > off else 45.0))
    headers = list(TURN_HDR_RE.finditer(pred))
    phrases: List[dict] = []
    for hi, hm in enumerate(headers):
        lspk = int(hm.group(1))
        body_start = hm.end()
        body_end = headers[hi + 1].start() if hi + 1 < len(headers) else len(pred)
        body = pred[body_start:body_end]
        # Split body at every [SEGMENT CAPTION: ...] marker
        seg_parts = SEG_CAP_RE.split(body)
        for sp in seg_parts:
            words = [(float(m.group(2)), float(m.group(3))) for m in WORD_TS_RE.finditer(sp)]
            words = [(max(0.0, min(cdur, s)), max(0.0, min(cdur, e))) for s, e in words if e > s]
            if not words:
                continue
            cur_s, cur_e = words[0]
            for ws, we in words[1:]:
                if ws - cur_e >= pause_thr:
                    if cur_e - cur_s >= min_dur:
                        phrases.append({"start_s": round(off + cur_s, 3), "end_s": round(off + cur_e, 3), "local_spk": lspk})
                    cur_s, cur_e = ws, we
                else:
                    cur_e = max(cur_e, we)
            if cur_e - cur_s >= min_dur:
                phrases.append({"start_s": round(off + cur_s, 3), "end_s": round(off + cur_e, 3), "local_spk": lspk})
    return phrases


def build_dora_split_turns(
    chunks: List[dict],
    wav16: np.ndarray,
    embedder,
    *,
    pause_thr: float = 0.70,
    min_dur: float = 0.65,
    min_sole_s: float = 0.55,
    cos_merge_thr: float = 0.36,
) -> Tuple[List[dict], Dict[str, np.ndarray], np.ndarray]:
    """Pure zero-PyAnnote boundary refinement using DoRA-v3/v2's own pauses & segment captions."""
    raw_phrases: List[dict] = []
    for ch in chunks:
        raw_phrases.extend(extract_dora_atomic_phrases(ch, pause_thr=pause_thr, min_dur=min_dur))
    raw_phrases.sort(key=lambda x: (x["start_s"], x["end_s"]))
    turns = [t for t in compute_pred_sole_spans(raw_phrases) if t["sole_dur_s"] >= min_sole_s]
    if not turns:
        return [], {}, np.zeros(0, dtype=np.float32)
    embs, _ = _embed_turns(turns, wav16, embedder)
    return _consolidate_adjacent(turns, embs, wav16, embedder, gap_thr=1.50, cos_thr=cos_merge_thr, max_span_s=16.0)
