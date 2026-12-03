import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from voice_annotation.core import turns, batches, cache_file, save
from voice_annotation.finish import join
from voice_annotation.verification import BRANCHES, score


class Checks(unittest.TestCase):
    def test_short_segments_never_cross_speaker(self):
        def word(text, a, b, sp):
            return dict(text=text, start=a, end=b, channel=sp, window=0)

        data = [
            word("Hi.", 0, 0.5, 1),
            word("Continue.", 0.6, 2.1, 1),
            word("Okay.", 2.2, 2.6, 2),
        ]
        a, b = turns(data, 2)
        self.assertEqual(len(a["segments"]), 1)
        self.assertEqual(a["segments"][0]["stop"], 2)
        self.assertEqual(b["segments"][0]["caption_status"], "too_short")

    def test_overlapping_words_stay_with_their_speaker(self):
        words = [
            dict(text=str(i), start=a, end=b, channel=c, window=0)
            for i, (a, b, c) in enumerate(
                [(0, 2, 0), (1, 1.2, 1), (1.6, 2.4, 0), (2.6, 2.9, 1), (3.8, 4, 0)]
            )
        ]
        diar = [
            dict(start=a, end=b, channel=c, window=0)
            for a, b, c in [(0, 2.4, 0), (1, 1.2, 1), (2.5, 3.4, 1), (3.8, 4, 0)]
        ]
        groups = turns(words, 2, diar)
        self.assertIn([0, 2], [t["word_indices"] for t in groups])
        self.assertIn([4], [t["word_indices"] for t in groups])
        self.assertEqual(
            sorted(i for t in groups for i in t["word_indices"]), list(range(5))
        )

    def test_padded_budget(self):
        groups = list(batches([4, 1, 5, 9], lambda x: x, 3, 10))
        self.assertEqual(groups, [[1, 4], [5], [9]])

    def test_mixed_channel_burst_remains_unattributed(self):
        with TemporaryDirectory() as dest:
            d = Path(dest)
            key = "sample"
            words = [dict(text="Hello", channel=0, window=0, start=0, end=3)]
            ts = turns(words, 2)
            ts[0]["caption"] = "speaks softly"
            ts[0]["segments"][0]["caption"] = "Pause gently."
            diar = [dict(channel=s, window=0, start=0, end=3) for s in (0, 1)]
            for stage, value in [
                ("asr", dict(duration=3, words=words, diarization=diar, warnings=[])),
                ("speakers", dict(method="fixture", turns=[dict(label="Unknown 1")])),
                (
                    "captions",
                    dict(
                        turns=ts, events=[dict(start=0.5, end=1, caption="Brief laugh")]
                    ),
                ),
            ]:
                save(cache_file(d, stage, key), value)
            obj = join(dict(id=key, roster={}), d)
            self.assertIsNone(obj["events"][0]["turn"])
            self.assertIn("[UNATTRIBUTED]", obj["inline"])

    def test_raw_ensemble_is_mean_of_cosines(self):
        a = np.array([[4.0, 0.0], [0.0, 2.0]])
        result = score(
            {k: a for k in BRANCHES},
            {k: a[::-1] for k in BRANCHES},
            [1, 2],
            [2, 1],
            None,
        )
        np.testing.assert_array_equal(result, np.array([[0, 1], [1, 0]]))


if __name__ == "__main__":
    unittest.main()
