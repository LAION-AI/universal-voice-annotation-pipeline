"""Rebuild historical calibration or evaluate both operating points using authorized SLUE audio."""

import argparse
from functools import lru_cache
import hashlib
import json
from math import gcd
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from voice_annotation.core import load, save
from voice_annotation.speakers import Ensemble
from voice_annotation.verification import BRANCHES, fit_branch, score


def augment(w, x):
    rate = x["rate"]
    if rate != 16000:
        g = gcd(rate, 16000)
        n = len(w)
        w = resample_poly(
            resample_poly(w, rate // g, 16000 // g), 16000 // g, rate // g
        )[:n]
    if x["echo_ms"]:
        d = 16 * x["echo_ms"]
        w[d:] += 0.12 * w[:-d].copy()
    if x["snr_db"] is not None:
        rms = np.sqrt(np.mean(w * w))
        w += np.random.default_rng(x["seed"]).standard_normal(
            len(w), dtype=np.float32
        ) * (rms * 10 ** (-x["snr_db"] / 20))
    return np.clip(w * 10 ** (x["gain_db"] / 20), -1, 1)


def boundaries(x):
    size = 80
    quiet = (
        np.max(np.abs(np.pad(x, (0, (-len(x)) % size)).reshape(-1, size)), axis=1)
        < 1e-6
    )
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False].astype(np.int8))).reshape(
        -1, 2
    )
    start = 0
    spans = []
    for a, b in [(a * size, b * size) for a, b in edges if b - a >= 25] + [
        (len(x), len(x))
    ]:
        a = min(a, len(x))
        if a - start >= 3200:
            spans.append((start, a))
        start = b
    return spans or [(0, len(x))]


def run(args):
    trial_root = Path(__file__).resolve().parents[1] / "experiments"
    trials = [
        json.loads(l)
        for l in (trial_root / "speaker-trials.jsonl").read_text().splitlines()
    ]
    targets = load(trial_root / "source-pcm-sha256.json")
    paths = {
        p.stem: p
        for p in args.audio.rglob("*")
        if p.suffix.lower() in (".flac", ".wav") and p.stem in targets
    }

    @lru_cache(maxsize=256)
    def pcm(key):
        if key not in paths:
            raise FileNotFoundError(f"Missing source clip {key}")
        w, rate = sf.read(paths[key], dtype="int16")
        if (
            rate != 16000
            or w.ndim != 1
            or hashlib.sha256(w.astype("<i2").tobytes()).hexdigest() != targets[key]
        ):
            raise ValueError(f"PCM mismatch for {key}")
        return w.astype("float32") / 32768

    args.work.mkdir(exist_ok=True, parents=True)
    split = {"fit": "fit", "test": "test", "threshold": "threshold"}[args.mode]
    model = None
    features = {k: [] for k in BRANCHES}
    results = []
    cal = (
        None
        if args.mode == "fit"
        else np.load(args.work / "calibration.npz", allow_pickle=False)
    )
    for ep in (v for v in trials if v["split"] == split):
        dest = args.work / (ep["id"] + ".npz")
        ref = ep["refs"]
        ts = ep["turns"]
        # Reconstruct the gold bounds and blind boundaries before learning any names.
        mix = []
        oracle = []
        offset = 0
        for t in ts:
            w = augment(pcm(t["clip"]).copy(), t["aug"])
            mix.extend((np.zeros(t["gap"], np.float32), w))
            offset += t["gap"]
            oracle.append((offset, offset + len(w)))
            offset += len(w)
        wave = np.concatenate(mix)
        spans = boundaries(wave)
        oracle = np.asarray(oracle)
        bounds = np.asarray(spans)
        if not dest.is_file():
            if model is None:
                model = Ensemble({**load(args.config), "calibration": None})
            rr = [
                model.embed(
                    augment(
                        pcm(r["clip"])[r["start"] : r["start"] + r["samples"]].copy(),
                        r["aug"],
                    )
                )
                for r in ref
            ]
            qq = [model.embed(wave[a:b]) for a, b in spans]
            arr = {
                k + "_refs": np.stack([v[k] for v in rr])
                if rr
                else np.empty((0, 256), np.float32)
                for k in BRANCHES
            }
            arr.update({k + "_query": np.stack([v[k] for v in qq]) for k in BRANCHES})
            tmp = dest.with_suffix(".tmp")
            with tmp.open("wb") as f:
                np.savez(f, **arr)
            tmp.replace(dest)
        with np.load(dest, allow_pickle=False) as f:
            r = {k: f[k + "_refs"] for k in BRANCHES}
            q = {k: f[k + "_query"] for k in BRANCHES}
        rd = [t["samples"] / 16000 for t in ref]
        qd = (bounds[:, 1] - bounds[:, 0]) / 16000
        ov = np.maximum(
            0,
            np.minimum(oracle[:, None, 1], bounds[None, :, 1])
            - np.maximum(oracle[:, None, 0], bounds[None, :, 0]),
        )
        if args.mode == "fit":
            keep = ov.max(0) >= 0.8 * (bounds[:, 1] - bounds[:, 0])
            people = [t["clip"].split("_", 1)[0] for t in ts]
            for k in BRANCHES:
                features[k].append(
                    dict(
                        refs=r[k],
                        query=q[k][keep],
                        all_people=people,
                        query_people=[people[i] for i in ov.argmax(0)[keep]],
                        ref_people=[t["clip"].split("_", 1)[0] for t in ref],
                        rd=rd,
                        qd=qd[keep],
                    )
                )
        elif ref:
            results.append(
                (ep, ov, oracle, score(r, q, rd, qd, None), score(r, q, rd, qd, cal))
            )
    if args.mode == "fit":
        artifact = {
            k + "_" + v: x for k in BRANCHES for v, x in fit_branch(features[k]).items()
        }
        np.savez(args.work / "calibration.npz", **artifact)
        return

    def metrics(which, threshold, margin):
        known = correct = unknown = rejected = 0
        for ep, ov, oracle, cosine, logit in results:
            mat = (cosine, logit)[which]
            names = [r["name"] for r in ep["refs"]]
            order = mat.argsort(axis=1)
            top = mat.max(1)
            gap = (
                top - np.take_along_axis(mat, order[:, -2, None], axis=1).ravel()
                if len(names) > 1
                else np.ones(len(top))
            )
            named = [
                names[j[-1]] if v >= threshold and m >= margin else None
                for j, v, m in zip(order, top, gap)
            ]
            for t, idx, v, span in zip(ep["turns"], ov.argmax(1), ov.max(1), oracle):
                valid = v >= 0.5 * (span[1] - span[0])
                y = t["label"]
                if y in names:
                    known += 1
                    correct += int(valid and named[idx] == y)
                else:
                    unknown += 1
                    rejected += int(valid and named[idx] is None)
        return dict(
            correct_known=correct,
            known=known,
            rejected_outsiders=rejected,
            outsiders=unknown,
            balanced=(correct / known + rejected / unknown) / 2,
        )

    result = {}
    for i, (name, th) in enumerate([("cosine", 0.28), ("qmf", 0.75)]):
        if args.mode == "threshold":
            cuts = np.arange(0.08, 0.70, 0.02) if i == 0 else np.arange(-3, 12.01, 0.25)
            margins = (
                (0, 0.025, 0.05, 0.075, 0.1, 0.15)
                if i == 0
                else (0, 0.1, 0.25, 0.5, 0.75, 1)
            )
            selected = max(
                ((t, m, metrics(i, t, m)) for t in cuts for m in margins),
                key=lambda p: p[2]["balanced"],
            )
            t, m, v = selected
            result[name] = dict(threshold=float(t), margin=float(m), **v)
        else:
            result[name] = metrics(i, th, 0)
    save(args.work / (args.mode + "-results.json"), result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["fit", "threshold", "test"])
    p.add_argument("audio", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("work", type=Path)
    run(p.parse_args())
