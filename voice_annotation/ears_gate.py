"""EARS-Medium Acoustic Verification Gate for Nemotron-3.5 DoRA-128 v3 / v2 Vocal Bursts.

Preserves 100% of DoRA-128 v3 / v2's context-aware expressive vocal-burst descriptions while gating
every predicted `[VOCAL BURST: start–end | description]` against real acoustic evidence:
  1. Structural sanity: drop inverted spans (end <= start), micro-bursts (< 0.08 s), and post-clip spans.
  2. EARS-Medium 50 Hz acoustic evidence (overlapping 30 s windows, 20 s hop, zero seam artifacts):
     require `max_frame_p >= thr_frame` (0.32) OR `max_onset_p >= thr_onset` (0.35) within a ±0.25 s collar.
  3. Anti-spam temporal NMS: collapse overlapping or rapid-fire burst loops (< 0.20 s gap) to the
     highest-evidence burst, eliminating 20–60 ms sniff/gasp repetition spam.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

SR = 16000
EARS_REPO = "laion/humaneness-ears-base-medium"
EARS_REV = "818506970d93c809a3295a0a02c40dee8ff2bfc3"
BURST_TAG_RE = re.compile(r"\[VOCAL BURST:\s*(\d+(?:\.\d+)?)[\u2013\-](\d+(?:\.\d+)?)\s*\|\s*([^\]]+?)\]")


def gate_bursts_from_curves(
    prediction: str,
    frame_p: np.ndarray,
    onset_p: np.ndarray,
    dur_s: float,
    *,
    min_dur_s: float = 0.08,
    collar_s: float = 0.25,
    thr_frame: float = 0.32,
    thr_onset: float = 0.35,
    min_gap_s: float = 0.20,
) -> Tuple[str, Dict[str, Any]]:
    """Pure-NumPy EARS burst gating given precomputed 50 Hz (frame_p, onset_p) curves."""
    n_f = len(frame_p)
    lines = [ln for ln in prediction.splitlines() if not ln.strip().startswith("Unattributed ")]
    text = "\n".join(lines)

    matches = list(BURST_TAG_RE.finditer(text))
    scored: List[Dict[str, Any]] = []
    for idx, m in enumerate(matches):
        s_t = float(m.group(1))
        e_t = float(m.group(2))
        desc = m.group(3).strip()
        d_t = e_t - s_t

        reason_drop: Optional[str] = None
        if e_t <= s_t:
            reason_drop = "inverted"
        elif d_t < min_dur_s:
            reason_drop = f"micro(<{int(min_dur_s * 1000)}ms)"
        elif s_t >= dur_s - 0.05:
            reason_drop = "post_clip"

        f0 = max(0, int(round((s_t - collar_s) * 50.0)))
        f1 = min(n_f, int(round((e_t + collar_s) * 50.0)) + 1)
        max_fp = float(frame_p[f0:f1].max()) if f1 > f0 else 0.0
        max_op = float(onset_p[f0:f1].max()) if f1 > f0 else 0.0
        if reason_drop is None and (max_fp < thr_frame and max_op < thr_onset):
            reason_drop = f"no_ears(fp={max_fp:.2f},op={max_op:.2f})"

        scored.append(
            {
                "idx": idx,
                "span": m.span(),
                "start": s_t,
                "end": e_t,
                "dur": d_t,
                "desc": desc,
                "max_fp": round(max_fp, 4),
                "max_op": round(max_op, 4),
                "score": max(max_fp, max_op),
                "reason_drop": reason_drop,
            }
        )

    # Anti-spam temporal NMS over surviving bursts
    survivors = [x for x in scored if x["reason_drop"] is None]
    survivors.sort(key=lambda x: x["score"], reverse=True)
    kept_indices = set()
    kept_intervals: List[Tuple[float, float]] = []
    for item in survivors:
        s_t, e_t = item["start"], item["end"]
        conflict = any((s_t < ke + min_gap_s and e_t > ks - min_gap_s) for ks, ke in kept_intervals)
        if conflict:
            item["reason_drop"] = f"nms_spam(<{int(min_gap_s * 1000)}ms)"
        else:
            kept_indices.add(item["idx"])
            kept_intervals.append((s_t, e_t))

    # Remove dropped burst tags cleanly from end to start
    chars = list(text)
    for item in reversed(scored):
        if item["idx"] not in kept_indices:
            a, b = item["span"]
            while a > 0 and chars[a - 1] == " ":
                a -= 1
            chars[a:b] = []

    cleaned = re.sub(r"[ \t]{2,}", " ", "".join(chars))
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    kept_list = [x for x in scored if x["idx"] in kept_indices]
    dropped_list = [x for x in scored if x["idx"] not in kept_indices]
    stats = {
        "n_raw_bursts": len(scored),
        "n_kept_bursts": len(kept_list),
        "n_dropped_bursts": len(dropped_list),
        "kept_bursts": [
            {
                "start": x["start"],
                "end": x["end"],
                "desc": x["desc"],
                "max_fp": x["max_fp"],
                "max_op": x["max_op"],
            }
            for x in kept_list
        ],
        "dropped_reasons": {x["reason_drop"]: sum(1 for y in dropped_list if y["reason_drop"] == x["reason_drop"]) for x in dropped_list},
    }
    return cleaned, stats


class EarsBurstGate:
    """Computes seamless 50 Hz EARS-Medium (frame_p, onset_p) curves for arbitrary-length audio
    and gates DoRA-128 v3 / v2 vocal bursts."""

    def __init__(self, ears_dir: Optional[Path] = None, device: str = "cuda:0"):
        import torch
        from huggingface_hub import snapshot_download
        from safetensors.torch import load_file
        from transformers import WhisperFeatureExtractor

        self.device = device
        if ears_dir is None:
            ears_dir = Path(
                snapshot_download(
                    EARS_REPO,
                    revision=EARS_REV,
                    allow_patterns=[
                        "inference.py",
                        "model.py",
                        "classes.json",
                        "*normalization.json",
                        "medium/config.json",
                        "medium/model.safetensors",
                        "medium/preprocessor_config.json",
                    ],
                )
            )
        else:
            ears_dir = Path(ears_dir)

        spec = importlib.util.spec_from_file_location("_ears_gate_mod", ears_dir / "model.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        classes = json.loads((ears_dir / "classes.json").read_text(encoding="utf-8"))["names"]
        med_dir = ears_dir / "medium"
        self.fe = WhisperFeatureExtractor.from_pretrained(str(med_dir), local_files_only=True)
        self.model = mod.LayeredMultiTaskWhisper(med_dir, len(classes), initialize_pretrained=False)
        self.model.load_state_dict(load_file(str(med_dir / "model.safetensors"), device="cpu"), strict=True)
        self.model.to(device).eval().requires_grad_(False)

    def _window_curves(self, part: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        import torch

        if len(part) < 1600:
            part = np.pad(part, (0, 1600 - len(part)))
        f = self.fe(
            [part],
            sampling_rate=SR,
            padding="longest",
            truncation=True,
            max_length=480000,
            return_attention_mask=True,
            return_tensors="np",
        )
        mel = f["input_features"].astype(np.float32)
        mask = f["attention_mask"].astype(np.int64)
        if mel.shape[-1] % 2:
            mel = np.pad(mel, ((0, 0), (0, 0), (0, 1)))
            mask = np.pad(mask, ((0, 0), (0, 1)))
        n_valid = int((mask.sum() + 1) // 2)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")):
            out = self.model(
                torch.from_numpy(mel).to(self.device),
                torch.from_numpy(mask).to(self.device),
                predict_events=False,
            )
        frame_p = out["frame"][0].float().sigmoid().cpu().numpy()[:n_valid]
        onset_p = out["onset"][0].float().sigmoid().cpu().numpy()[:n_valid]
        return frame_p, onset_p

    def extract_curves(self, wav16: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """Return seamless 50 Hz (frame_p, onset_p, dur_s) across arbitrary audio length."""
        dur_s = len(wav16) / float(SR)
        total_f = max(1, int(round(dur_s * 50.0)))
        if dur_s <= 30.0:
            fp, op = self._window_curves(wav16)
            return fp, op, dur_s

        frame_full = np.zeros(total_f, dtype=np.float32)
        onset_full = np.zeros(total_f, dtype=np.float32)
        win_s, hop_s = 30.0, 20.0
        starts: List[float] = []
        s = 0.0
        while s < dur_s:
            starts.append(s)
            if s + win_s >= dur_s:
                break
            s += hop_s

        for wi, st_s in enumerate(starts):
            s0 = int(round(st_s * SR))
            part = wav16[s0 : s0 + int(win_s * SR)]
            fp, op = self._window_curves(part)
            keep_l_s = 0.0 if wi == 0 else 5.0
            keep_r_s = win_s if wi == len(starts) - 1 else 25.0
            kl = int(round(keep_l_s * 50.0))
            kr = min(len(fp), int(round(keep_r_s * 50.0)))
            g0 = int(round((st_s + keep_l_s) * 50.0))
            n_copy = min(kr - kl, total_f - g0)
            if n_copy > 0:
                frame_full[g0 : g0 + n_copy] = fp[kl : kl + n_copy]
                onset_full[g0 : g0 + n_copy] = op[kl : kl + n_copy]
        return frame_full, onset_full, dur_s

    def gate_prediction(
        self,
        prediction: str,
        wav16: np.ndarray,
        *,
        min_dur_s: float = 0.08,
        collar_s: float = 0.25,
        thr_frame: float = 0.32,
        thr_onset: float = 0.35,
        min_gap_s: float = 0.20,
    ) -> Tuple[str, Dict[str, Any]]:
        fp, op, dur_s = self.extract_curves(wav16)
        return gate_bursts_from_curves(
            prediction,
            fp,
            op,
            dur_s,
            min_dur_s=min_dur_s,
            collar_s=collar_s,
            thr_frame=thr_frame,
            thr_onset=thr_onset,
            min_gap_s=min_gap_s,
        )
