"""Reproduce the three continuous excerpts using AMI's manual words, before inference."""

import argparse
import json
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import soundfile as sf

SOURCE = "https://huggingface.co/datasets/FluidInference/ami-corpus-mirror/tree/722d8891643e1e4dc62cfd0d198fa05a1646c3cc"
TARGET, REFERENCE = "ES2004a", "ES2004b"


def intervals(archive, meeting):
    people = {}
    laughs = []
    for channel in "ABCD":
        root = ET.fromstring(archive.read(f"words/{meeting}.{channel}.words.xml"))
        turns = []
        for el in root:
            if "starttime" not in el.attrib or "endtime" not in el.attrib:
                continue
            a, b = float(el.attrib["starttime"]), float(el.attrib["endtime"])
            if b <= a:
                continue
            if el.tag == "w" and not el.get("punc"):
                turns.append((a, b))
            if "laugh" in str(el.attrib).lower():
                laughs.append((a, b))
        people[channel] = turns
    return people, laughs


def summary(people, start, end):
    return {
        k: sum(max(0, min(b, end) - max(a, start)) for a, b in times)
        for k, times in people.items()
    }


def cut(wave, start, duration, path):
    with sf.SoundFile(wave) as f:
        rate = f.samplerate
        f.seek(round(start * rate))
        x = f.read(round(duration * rate), dtype="int16")
        assert len(x) == round(duration * rate) and f.channels == 1
    sf.write(path, x, rate)
    if path.stem.startswith("meeting-"):
        sf.write(path.with_suffix(".mp3"), x, rate, format="MP3")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.archive_dir / "ami_public_manual_1.6.2.zip") as z:
        a, laughs = intervals(z, TARGET)
        b, _ = intervals(z, REFERENCE)
        meetings = ET.fromstring(
            z.read(next(n for n in z.namelist() if n.endswith("/meetings.xml")))
        )

        def mapping(meet):
            el = next(e for e in meetings.iter() if e.get("observation") == meet)
            return {
                k.get("nxt_agent"): k.get("global_name")
                for k in el
                if k.tag == "speaker"
            }

        assert mapping(TARGET) == mapping(REFERENCE)
    used = []
    examples = []
    sources = []
    for count, dur in [(2, 16), (3, 21), (4, 28)]:
        opt = []
        for start in range(2, int(max(v[-1][1] for v in a.values())) - dur, 2):
            end = start + dur
            if any(start < y + 1 and x - 1 < end for x, y in used):
                continue
            coverage = summary(a, start, end)
            active = sorted(k for k, v in coverage.items() if v > 0)
            if len(active) != count or min(coverage[k] for k in active) < 1.3:
                continue
            opt.append(
                (
                    any(start <= x < end for x, y in laughs),
                    min(coverage[k] for k in active),
                    -start,
                    active,
                )
            )
        _, _, neg, active = max(opt)
        start = -neg
        used.append((start, start + dur))
        key = f"meeting-{count}"
        cut(
            args.archive_dir / (TARGET + ".Mix-Headset.wav"),
            start,
            dur,
            args.out / (key + ".flac"),
        )
        roster = {}
        for channel in active[: max(1, count - 2)]:
            alias = "Guest-" + channel
            ref = f"enrollment-{channel}.flac"
            opts = []
            for sec in range(1, int(max(v[-1][1] for v in b.values())) - 6):
                cover = summary(b, sec, sec + 6)
                if cover[channel] > 4.2 and all(
                    v == 0 for k, v in cover.items() if k != channel
                ):
                    opts.append((cover[channel], -sec))
            refstart = -max(opts)[1]
            if not (args.out / ref).is_file():
                cut(
                    args.archive_dir / (REFERENCE + ".Mix-Headset.wav"),
                    refstart,
                    6,
                    args.out / ref,
                )
                sources.append(
                    dict(
                        file=ref,
                        meeting=REFERENCE,
                        start=refstart,
                        end=refstart + 6,
                        channel=channel,
                    )
                )
            roster[alias] = ref
        examples.append(dict(id=key, audio=key + ".flac", roster=roster))
        sources.append(
            dict(
                file=key + ".flac",
                meeting=TARGET,
                start=start,
                end=start + dur,
                annotated_participants=active,
                roster=list(roster),
            )
        )
    (args.out / "manifest.jsonl").write_text(
        "".join(json.dumps(x) + "\n" for x in examples)
    )
    (args.out / "source.json").write_text(
        json.dumps(
            dict(
                source=SOURCE,
                credit="AMI Consortium, University of Edinburgh",
                license="CC BY 4.0",
                changes="Continuous time crops; lossless FLAC inputs, MP3 listening copies.",
                clips=sources,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
