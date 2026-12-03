"""Audit predicted names against AMI's human word times on the three published crops."""

import argparse
from collections import Counter
import json
from pathlib import Path
import zipfile

from prepare_ami import intervals, summary


def reference(people, start, end):
    activity = summary(people, start, end)
    top = max(activity, key=activity.get)
    amount = activity[top]
    if amount < 0.4 or amount < 0.8 * sum(activity.values()):
        return None
    return "Guest-" + top


def classify(speaker, expected, roster):
    if expected is None:
        return "ambiguous_manual_activity"
    if expected in roster:
        if not speaker["known"]:
            return "enrolled_abstained"
        return (
            "enrolled_correct"
            if speaker["label"] == expected
            else "enrolled_wrong_name"
        )
    return "outsider_false_name" if speaker["known"] else "outsider_rejected"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "annotations", type=Path, help="AMI manual annotations v1.6.2 ZIP"
    )
    parser.add_argument("examples", type=Path, help="Directory containing source.json")
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    clips = json.loads((args.examples / "source.json").read_text())["clips"]
    result = {}
    counts = Counter()
    with zipfile.ZipFile(args.annotations) as archive:
        for clip in clips:
            if "annotated_participants" not in clip:
                continue
            people, _ = intervals(archive, clip["meeting"])
            key = Path(clip["file"]).stem
            prediction = json.loads((args.predictions / (key + ".json")).read_text())
            observations = []
            for turn in prediction["turns"]:
                start, end = turn["start"], turn["end"]
                who = reference(people, clip["start"] + start, clip["start"] + end)
                speaker = turn["speaker"]
                status = classify(speaker, who, prediction["roster"])
                counts[status] += 1
                observations.append(
                    dict(
                        start=start,
                        end=end,
                        dominant_reference=who,
                        prediction=speaker["label"],
                        outcome=status,
                    )
                )
            result[key] = observations
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(
        json.dumps(dict(counts=counts, turns=result), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
