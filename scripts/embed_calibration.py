"""Generate fit inputs from independently labeled, user-supplied speech recordings."""

import argparse
import json
from pathlib import Path
import numpy as np
from voice_annotation.core import load, save
from voice_annotation.speakers import Ensemble
from voice_annotation.verification import BRANCHES


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    model = Ensemble({**load(args.config), "calibration": None})
    for n, line in enumerate(args.episodes.read_text().splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        dest = args.out / f"episode-{n:06}"
        if not row["refs"] or not row["queries"]:
            raise ValueError("Both reference and query clips are required")

        def embed(items):
            v = []
            dur = []
            people = []
            paths = set()
            for item in items:
                path = (args.episodes.parent / item["audio"]).resolve(strict=True)
                vec, seconds = model.enroll(path)
                v.append(vec)
                dur.append(seconds)
                people.append(item["person"])
                paths.add(path)
            return v, dur, people, paths

        refs, rd, rp, rpaths = embed(row["refs"])
        query, qd, qp, qpaths = embed(row["queries"])
        if rpaths & qpaths:
            raise ValueError("Use independent query and enrollment audio")
        dest.mkdir(parents=True, exist_ok=True)
        arr = {k + "_refs": np.stack([v[k] for v in refs]) for k in BRANCHES}
        arr.update({k + "_query": np.stack([v[k] for v in query]) for k in BRANCHES})
        np.savez(dest / "features.npz", **arr)
        save(
            dest / "metadata.json",
            dict(
                rd=rd,
                qd=qd,
                ref_people=rp,
                query_people=qp,
                all_people=sorted(set(rp + qp)),
            ),
        )


if __name__ == "__main__":
    main()
