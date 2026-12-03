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


def uncontested_activity(diar):
    """Piecewise timeline of sole active channels, independent within each ASR window."""
    from collections import Counter, defaultdict

    changes = defaultdict(list)
    for d in diar:
        changes[d["window"]].extend(
            [(d["start"], d["channel"], 1), (d["end"], d["channel"], -1)]
        )
    sole = defaultdict(list)
    for window, events in changes.items():
        active = Counter()
        previous = 0
        for now, channel, delta in sorted(events, key=lambda e: e[0]):
            if previous < now and len(active) == 1:
                owner = next(iter(active))
                spans = sole[window]
                if spans and spans[-1][1] == previous and spans[-1][2] == owner:
                    spans[-1] = (spans[-1][0], now, owner)
                else:
                    spans.append((previous, now, owner))
            active[channel] += delta
            if not active[channel]:
                del active[channel]
            previous = now
    return sole


def turns(words, minimum, diar=()):
    """Track a speaker through overlapping words and attach each word to exactly one turn."""
    from collections import defaultdict

    streams = defaultdict(list)
    for i, w in enumerate(words):
        streams[w["window"], w["channel"]].append(i)
    sole = uncontested_activity(diar)
    result = []
    for (window, channel), indices in streams.items():
        groups = []
        for i in indices:
            start = words[i]["start"]
            prev = words[groups[-1][-1]]["end"] if groups else start
            intervening = start - prev >= 0.35 and any(
                other != channel and min(start, b) - max(prev, a) >= 0.35
                for a, b, other in sole[window]
            )
            if not groups or start - prev > 2 or intervening:
                groups.append([])
            groups[-1].append(i)
        for group in groups:
            segments = []
            sentence = []
            for pos, i in enumerate(group):
                w = words[i]
                sentence.append(i)
                last = pos + 1 == len(group)
                if not (
                    last
                    or re.search(r'[.!?。！？][”’"\x27]?$', w["text"])
                    or words[group[pos + 1]]["start"] - w["end"] > 0.45
                ):
                    continue
                a, b = (
                    words[sentence[0]]["start"],
                    max(words[j]["end"] for j in sentence),
                )
                if segments and (
                    segments[-1]["end"] - segments[-1]["start"] < minimum
                    or b - a < minimum
                ):
                    seg = segments[-1]
                    seg["word_indices"].extend(sentence)
                    seg["stop"] = i + 1
                    seg["end"] = max(seg["end"], b)
                else:
                    segments.append(
                        dict(
                            start=a,
                            end=b,
                            first=sentence[0],
                            stop=i + 1,
                            word_indices=sentence,
                            caption=None,
                        )
                    )
                sentence = []
            for seg in segments:
                if seg["end"] - seg["start"] < minimum:
                    seg["caption_status"] = "too_short"
            result.append(
                dict(
                    window=window,
                    channel=channel,
                    first=group[0],
                    stop=group[-1] + 1,
                    word_indices=group,
                    start=words[group[0]]["start"],
                    end=max(words[i]["end"] for i in group),
                    segments=segments,
                )
            )
    return sorted(result, key=lambda t: (t["start"], t["first"]))


def cache_file(out, kind, key):
    return out / "stages" / kind / (key + ".json")
