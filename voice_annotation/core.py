import hashlib
import json
import math
import os
import re
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 16000
KINDS = ("asr", "ears", "speakers", "captions")


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    )
    tmp.replace(path)


def load(path):
    return json.loads(path.read_text())


def audio(path):
    x, rate = sf.read(path, dtype="float32", always_2d=True)
    if not len(x) or not np.isfinite(x).all():
        raise ValueError(f"Invalid audio: {path.name}")
    x = x.mean(axis=1)
    if rate != RATE:
        g = math.gcd(rate, RATE)
        x = resample_poly(x, RATE // g, rate // g).astype("float32")
    return x


def manifest(path):
    rows = []
    seen = set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = row["id"]
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", key) or key in seen:
            raise ValueError(f"Invalid or duplicate recording ID: {key}")
        seen.add(key)
        refs = row.get("roster", {})
        if not isinstance(refs, dict) or any(
            not isinstance(k, str) or not k.strip() or k.startswith("Unknown")
            for k in refs
        ):
            raise ValueError(
                "Provide unique nonempty aliases outside the reserved Unknown namespace"
            )
        paths = {k: (path.parent / v).resolve(strict=True) for k, v in refs.items()}
        target = (path.parent / row["audio"]).resolve(strict=True)
        if target in paths.values() or len(set(paths.values())) != len(paths):
            raise ValueError(f"Duplicate target or reference audio in {key}")
        rows.append(dict(id=key, audio=target, roster=paths))
    if not rows:
        raise ValueError("Empty input manifest")
    return rows


def batches(items, length, limit, seconds):
    ordered = sorted(items, key=length)
    batch = []
    longest = 0
    for item in ordered:
        longest = max(longest, length(item))
        if batch and (len(batch) >= limit or (len(batch) + 1) * longest > seconds):
            yield batch
            batch = []
            longest = length(item)
        batch.append(item)
    if batch:
        yield batch


def adaptive(fn, rows):
    """Retry only CUDA out-of-memory with smaller batches, outside the exception frame."""
    import torch

    try:
        return fn(rows)
    except torch.OutOfMemoryError:
        if len(rows) == 1:
            raise
    torch.cuda.empty_cache()
    i = len(rows) // 2
    return adaptive(fn, rows[:i]) + adaptive(fn, rows[i:])


def chunks(x, max_s):
    start = 0
    while start < len(x):
        end = min(len(x), start + round(max_s * RATE))
        if end < len(x):
            lo = end - RATE
            block = 160
            levels = np.mean(x[lo:end].reshape(-1, block) ** 2, axis=1)
            end = lo + int(levels.argmin()) * block
        yield start, end
        start = end


def turns(words, minimum):
    """Within a diarized turn, absorb short sentences into a same-speaker neighbor."""
    result = []
    for i, w in enumerate(words):
        if (
            not result
            or (w["channel"], w["window"])
            != (result[-1]["channel"], result[-1]["window"])
            or w["start"] - words[i - 1]["end"] > 2.0
        ):
            result.append(
                dict(
                    channel=w["channel"],
                    window=w["window"],
                    first=i,
                    stop=i,
                    start=w["start"],
                    end=w["end"],
                    segments=[],
                )
            )
        t = result[-1]
        t["stop"] = i + 1
        t["end"] = max(t["end"], w["end"])
    for t in result:
        spans = []
        a = t["first"]
        for i in range(a, t["stop"]):
            w = words[i]
            if (
                i + 1 == t["stop"]
                or re.search(r'[.!?。！？][”’"\x27]?$', w["text"])
                or words[i + 1]["start"] - w["end"] > 0.45
            ):
                if spans and (
                    spans[-1]["end"] - spans[-1]["start"] < minimum
                    or w["end"] - words[a]["start"] < minimum
                ):
                    spans[-1].update(stop=i + 1, end=w["end"])
                else:
                    spans.append(
                        dict(first=a, stop=i + 1, start=words[a]["start"], end=w["end"])
                    )
                a = i + 1
        for s in spans:
            s["caption"] = None
            if s["end"] - s["start"] < minimum:
                s["caption_status"] = "too_short"
        t["segments"] = spans
    return result


def cache_file(out, kind, key):
    return out / "stages" / kind / (key + ".json")
