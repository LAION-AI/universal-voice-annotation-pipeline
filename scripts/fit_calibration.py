"""Build a private AS-Norm/QMF artifact from enrollment and independent query vectors.

An episode directory has metadata.json and a matrix pair per branch in features.npz.
See docs/speaker-verification.md for the format and the held-out threshold step.
"""

import argparse
import json
from pathlib import Path
import numpy as np
from voice_annotation.verification import BRANCHES, fit_branch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    combined = {}
    for branch in BRANCHES:
        episodes = []
        for meta in sorted(a.fit.glob("*/metadata.json")):
            ep = json.loads(meta.read_text())
            with np.load(meta.with_name("features.npz"), allow_pickle=False) as f:
                ep.update(refs=f[branch + "_refs"], query=f[branch + "_query"])
            episodes.append(ep)
        obj = fit_branch(episodes)
        combined.update({branch + "_" + k: v for k, v in obj.items()})
    np.savez(a.output, **combined)


if __name__ == "__main__":
    main()
