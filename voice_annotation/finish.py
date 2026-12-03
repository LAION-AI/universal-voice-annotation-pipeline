from .core import cache_file, load, save


def join(row, out):
    key = row["id"]
    asr = load(cache_file(out, "asr", key))
    speaker = load(cache_file(out, "speakers", key))
    caps = load(cache_file(out, "captions", key))
    turns = caps["turns"]
    events = caps["events"]
    for turn, pred in zip(turns, speaker["turns"], strict=True):
        turn["speaker"] = pred
    for event in events:
        mid = (event["start"] + event["end"]) / 2
        active = {
            (d["window"], d["channel"])
            for d in asr["diarization"]
            if d["start"] <= mid < d["end"]
        }
        owners = [
            i
            for i, t in enumerate(turns)
            if t["start"] <= mid <= t["end"] and (t["window"], t["channel"]) in active
        ]
        event["turn"] = owners[0] if len(active) == 1 and len(owners) == 1 else None
    parts = []

    def burst(e):
        return f"[VOCAL BURST {e['start']:.2f}–{e['end']:.2f}: {e['caption'] or 'caption unavailable'}]"

    for i, turn in enumerate(turns):
        tag = turn["speaker"]["label"]
        heading = f"{tag} <{turn['start']:.2f}–{turn['end']:.2f}> [FULL CAPTION: {turn['caption'] or 'caption unavailable'}]"
        inline = []
        for seg in turn["segments"]:
            if seg["caption"]:
                inline.append((seg["start"], 0, f"[SEGMENT CAPTION: {seg['caption']}]"))
        for index in turn["word_indices"]:
            word = asr["words"][index]
            inline.append((word["start"], 2, word["text"]))
        inline.extend((e["start"], 1, burst(e)) for e in events if e["turn"] == i)
        parts.append(
            (
                turn["start"],
                heading
                + "\n"
                + " ".join(v for _, _, v in sorted(inline, key=lambda p: (p[0], p[1]))),
            )
        )
    parts.extend(
        (e["start"], "[UNATTRIBUTED] " + burst(e)) for e in events if e["turn"] is None
    )
    obj = dict(
        schema_version=1,
        id=key,
        duration=asr["duration"],
        roster=list(row["roster"]),
        words=asr["words"],
        turns=turns,
        diarization=asr["diarization"],
        events=events,
        warnings=asr["warnings"],
        verification={k: v for k, v in speaker.items() if k != "turns"},
        inline="\n\n".join(v for _, v in sorted(parts, key=lambda p: p[0])),
    )
    save(out / "predictions" / (key + ".json"), obj)
    return obj
