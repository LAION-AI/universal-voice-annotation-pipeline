import sys
import numpy as np
import torch
from .core import RATE, adaptive, audio, batches


class Detector:
    def __init__(self, cfg):
        sys.path.insert(0, str(cfg["ears"]))
        from inference import Predictor

        self.net = Predictor(
            cfg["ears"], model_size="medium", device="cuda:0", threads=2
        )

    @torch.inference_mode()
    def infer(self, group):
        feat = self.net.extractor(
            [w for _, _, w, _ in group],
            sampling_rate=RATE,
            padding="longest",
            truncation=True,
            max_length=480000,
            return_attention_mask=True,
            return_tensors="pt",
        )
        mel, mask = feat.input_features.cuda(), feat.attention_mask.cuda()
        if mel.shape[-1] % 2:
            mel = torch.nn.functional.pad(mel, (0, 1))
            mask = torch.nn.functional.pad(mask, (0, 1))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = self.net.model(
                mel, mask, predict_events=True, event_threshold=0.5, max_pred_events=32
            )
        frames = p["frame"].float().sigmoid().cpu().numpy()
        lens = ((mask.sum(-1) + 1) // 2).tolist()
        proposal_arrays = [
            p[k].cpu().numpy()
            for k in (
                "predicted_event_starts",
                "predicted_event_ends",
                "predicted_event_valid",
            )
        ]
        out = []
        for i, (key, origin, w, last) in enumerate(group):
            flags = (frames[i, : lens[i]] >= 0.5).astype(np.int8)
            edges = np.diff(np.pad(flags, (1, 1)))
            regions = []
            for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                if regions and a - regions[-1][1] <= 3:
                    regions[-1][1] = b
                else:
                    regions.append([a, b])
            starts, ends, valid = (arr[i] for arr in proposal_arrays)
            events = []
            for a, b in regions:
                t0, t1 = float(a) * 0.02, min(len(w) / RATE, float(b) * 0.02)
                if t1 <= t0 or not np.any(valid & (starts < b) & (ends > a)):
                    continue
                # A two-second shared context assigns each midpoint to one window.
                mid = (t0 + t1) / 2
                if (origin and mid < 1) or (not last and mid >= 29):
                    continue
                events.append(
                    (round(t0 + origin / RATE, 4), round(t1 + origin / RATE, 4))
                )
            out.append((key, events))
        return out

    def process(self, rows, args):
        items = []
        data = {r["id"]: [] for r in rows}
        for row in rows:
            x = audio(row["audio"])
            for start in range(0, len(x), 28 * RATE):
                w = x[start : start + 30 * RATE]
                last = start + len(w) >= len(x)
                if len(w) >= 1600:
                    items.append((row["id"], start, w, last))
                if last:
                    break
        for group in batches(
            items, lambda v: len(v[2]) / RATE, args.batch, args.batch_seconds
        ):
            for key, spans in adaptive(self.infer, group):
                data[key].extend(spans)
        for key, spans in data.items():
            merged = []
            for a, b in sorted(spans):
                if merged and a <= merged[-1]["end"] + 0.060001:
                    merged[-1]["end"] = max(b, merged[-1]["end"])
                else:
                    merged.append(dict(start=a, end=b))
            data[key] = merged
        return data
