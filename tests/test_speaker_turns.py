import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from voice_annotation.core import RATE, cache_file, save, uncontested_activity
from voice_annotation.speakers import Ensemble, clear_crop
from voice_annotation.verification import BRANCHES, unit


class SpeakerChecks(unittest.TestCase):
    def test_overlap_excluded_from_comparison(self):
        diar = [
            dict(window=0, channel=c, start=a, end=b)
            for c, a, b in [(0, 0, 12), (1, 1, 8), (1, 8, 8.5)]
        ]
        activity = uncontested_activity(diar)
        self.assertEqual(
            clear_crop(dict(window=0, channel=0, start=0, end=11), activity), (8.5, 11)
        )
        self.assertIsNone(
            clear_crop(dict(window=0, channel=1, start=1, end=8.5), activity)
        )

    def test_anonymous_clusters_match_full_cosine_matrix(self):
        features = [
            np.array([np.cos(v), np.sin(v)], dtype=np.float32)
            for v in (0, 0.6, 3.1, 3.2, 1.4, -0.5)
        ]
        vectors = {k: unit(np.stack(features)) for k in BRANCHES}
        sim = np.mean([x @ x.T for x in vectors.values()], axis=0)
        clusters = []
        expected = []
        for i in range(len(features)):
            means = [sim[i, members].mean() for members in clusters]
            c = int(np.argmax(means)) if means and max(means) >= 0.4 else len(clusters)
            if c == len(clusters):
                clusters.append([])
            clusters[c].append(i)
            expected.append(f"Unknown {c + 1}")
        model = Ensemble.__new__(Ensemble)
        model.threshold, model.margin, model.unknown_threshold, model.cal = (
            0.28,
            0,
            0.4,
            None,
        )
        turns = [
            dict(window=0, channel=i, start=2 * i, end=2 * i + 1.5)
            for i in range(len(features))
        ]
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            save(cache_file(out, "asr", "target"), dict(diarization=turns, turns=turns))
            from argparse import Namespace

            with (
                patch(
                    "voice_annotation.speakers.audio",
                    return_value=np.zeros(12 * RATE, dtype=np.float32),
                ),
                patch.object(
                    model,
                    "embed",
                    side_effect=[{k: v for k in BRANCHES} for v in features],
                ),
            ):
                rows = model.process(
                    [dict(id="target", audio="fixture", roster={})], Namespace(out=out)
                )
        self.assertEqual([x["label"] for x in rows["target"]["turns"]], expected)


if __name__ == "__main__":
    unittest.main()
