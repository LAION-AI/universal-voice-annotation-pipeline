"""Write an expanded timing manifest. Repetitions are explicit in their recording IDs."""

import argparse
import json
from pathlib import Path
from voice_annotation.core import manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=2)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    rows = manifest(args.input)
    with args.output.open("x") as out:
        for i in range(args.repeats):
            for r in rows:
                out.write(
                    json.dumps(
                        dict(
                            id=f"{r['id']}-rep{i + 1}",
                            audio=str(r["audio"]),
                            roster={a: str(v) for a, v in r["roster"].items()},
                        )
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()
