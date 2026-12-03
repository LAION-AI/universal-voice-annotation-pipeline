from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import sys
import types
from pathlib import Path
import numpy as np
import torch
from .core import RATE, audio, cache_file, load, uncontested_activity
from .verification import BRANCHES, unit, score


def clear_crop(turn, sole):
    """Longest intersection of this turn with an interval where its channel is alone."""
    channel = turn["channel"]
    if channel is None:
        return None
    spans = [
        (max(turn["start"], start), min(turn["end"], end))
        for start, end, owner in sole[turn["window"]]
        if owner == channel and start < turn["end"] and end > turn["start"]
    ]
    if not spans:
        return None
    lo, hi = max(spans, key=lambda s: s[1] - s[0])
    if hi - lo < 1.0:
        return None
    mid = (lo + hi) / 2
    return max(lo, mid - 6), min(hi, mid + 6)


class Ensemble:
    def __init__(self, cfg):
        import kaldi_native_fbank as knf
        import onnxruntime as ort
        import yaml

        self.cfg = cfg
        self.cal = (
            np.load(cfg["calibration"], allow_pickle=False)
            if cfg.get("calibration")
            else None
        )
        self.threshold = float(
            cfg.get("score_threshold", 0.75 if self.cal is not None else 0.28)
        )
        self.margin = float(cfg.get("min_margin", 0))
        self.unknown_threshold = float(cfg.get("anonymous_cosine", 0.275))
        self.fb = knf.FbankOptions()
        self.fb.mel_opts.num_bins = 80
        self.fb.frame_opts.dither = 0
        self.fb.frame_opts.window_type = "hamming"
        self.pool = ThreadPoolExecutor(max_workers=3)
        self.sessions = {}
        root = Path(cfg["speaker_models"])
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = int(cfg.get("onnx_threads", 2))
        opt.inter_op_num_threads = 1
        for branch in BRANCHES[:-1]:
            self.sessions[branch] = ort.InferenceSession(
                str(root / (branch + ".onnx")),
                sess_options=opt,
                providers=["CPUExecutionProvider"],
            )
        src = Path(cfg["wespeaker_source"]) / "wespeaker"
        for name, path in [
            ("wespeaker", src),
            ("wespeaker.models", src / "models"),
            ("wespeaker.frontend", src / "frontend"),
        ]:
            mod = types.ModuleType(name)
            mod.__path__ = [str(path)]
            sys.modules[name] = mod
        sys.modules["wespeaker"].models = sys.modules["wespeaker.models"]
        sys.modules["wespeaker"].frontend = sys.modules["wespeaker.frontend"]
        from wespeaker.models.w2vbert_adapter_mfa import W2VBert_Adapter_MFA
        from wespeaker.frontend.w2vbert import W2VBertFrontend

        settings = yaml.safe_load((root / "w2v/config.yaml").read_text())
        model = W2VBert_Adapter_MFA(**settings["model_args"])
        kw = dict(
            settings["dataset_args"]["w2vbert_args"],
            model_name=str(root / "bert"),
            download_dir=str(root),
        )
        if kw.get("model_config_file"):
            kw["model_config_file"] = str(root / "bert/config.json")
        model.add_module("frontend", W2VBertFrontend(**kw, sample_rate=RATE))
        state = torch.load(
            root / "w2v/avg_model.pt", weights_only=True, map_location="cpu"
        )
        missing, extra = model.load_state_dict(
            state.get("state_dict", state), strict=False
        )
        if any("projection" not in k for k in missing + extra):
            raise RuntimeError("WeSpeaker checkpoint mismatch")
        self.model = model.eval().to("cuda:0")

    @torch.inference_mode()
    def embed(self, x):
        import kaldi_native_fbank as knf

        fb = knf.OnlineFbank(self.fb)
        fb.accept_waveform(RATE, (x * 32768).tolist())
        fb.input_finished()
        f = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])
        f = (f - f.mean(0))[None]
        jobs = {
            k: self.pool.submit(s.run, None, {s.get_inputs()[0].name: f})
            for k, s in self.sessions.items()
        }
        w = torch.from_numpy(x)[None].cuda()
        h, _ = self.model.frontend(w, torch.tensor([len(x)], device=w.device))
        result = {"w2v": self.model(h)[-1].flatten().float().cpu().numpy()}
        result.update({k: v.result()[0].reshape(-1) for k, v in jobs.items()})
        for v in result.values():
            unit(v)
        return result

    @lru_cache(maxsize=256)
    def enroll(self, path):
        wave = audio(path)
        if not RATE <= len(wave) <= 30 * RATE:
            raise ValueError("Use an isolated 1–30 second enrollment clip")
        if np.max(np.abs(wave)) < 1e-4:
            raise ValueError(
                "Enrollment clip contains no measurable speech-level signal"
            )
        return self.embed(wave), len(wave) / RATE

    def process(self, rows, args):
        result = {}
        for row in rows:
            key = row["id"]
            wav = audio(row["audio"])
            asr = load(cache_file(args.out, "asr", key))
            turns = asr["turns"]
            refs = [self.enroll(p) for p in row["roster"].values()]
            names = list(row["roster"])
            good = []
            answers = []
            centroids = []
            sizes = []
            sole = uncontested_activity(asr["diarization"])
            for i, t in enumerate(turns):
                crop = clear_crop(t, sole)
                answers.append(
                    dict(
                        label=None,
                        known=False,
                        best_score=None,
                        margin=None,
                        verification_crop=crop,
                    )
                )
                if crop:
                    a, b = (round(v * RATE) for v in crop)
                    vec = self.embed(wav[a:b])
                    good.append((i, vec, (b - a) / RATE))
            if good:
                q = {k: np.stack([v[k] for _, v, _ in good]) for k in BRANCHES}
                # Dot products in this space equal the average of the four branch cosines.
                anonymous = np.concatenate([unit(q[k]) for k in BRANCHES], axis=1)
                anonymous /= np.sqrt(len(BRANCHES))
                if refs:
                    r = {k: np.stack([v[k] for v, _ in refs]) for k in BRANCHES}
                    scores = score(
                        r, q, [d for _, d in refs], [d for _, _, d in good], self.cal
                    )
                for j, (i, _, _) in enumerate(good):
                    a = answers[i]
                    if refs:
                        vals = scores[j]
                        order = np.argsort(vals)
                        top = order[-1]
                        margin = (
                            float(vals[top] - vals[order[-2]])
                            if len(vals) > 1
                            else None
                        )
                        a.update(best_score=float(vals[top]), margin=margin)
                        if (
                            vals[top] >= self.threshold
                            and (margin is None or margin >= self.margin)
                            and (len(vals) == 1 or margin > 1e-8)
                        ):
                            a.update(label=names[top], known=True)
                            continue
                    vector = anonymous[j]
                    sims = [float(vector @ mean) for mean in centroids]
                    c = int(np.argmax(sims)) if sims else 0
                    if not sims or sims[c] < self.unknown_threshold:
                        c = len(centroids)
                        centroids.append(vector.copy())
                        sizes.append(1)
                    else:
                        sizes[c] += 1
                        centroids[c] += (vector - centroids[c]) / sizes[c]
                    a["label"] = f"Unknown {c + 1}"
            n = len(centroids)
            for a in answers:
                if a["label"] is None:
                    n += 1
                    a.update(
                        label=f"Unknown {n}", reason="insufficient uncontested speech"
                    )
            result[key] = dict(
                method="AS-Norm QMF" if self.cal is not None else "mean cosine",
                threshold=self.threshold,
                min_margin=self.margin,
                turns=answers,
            )
        return result
