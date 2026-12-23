import unittest
import numpy as np

from voice_annotation.boundaries import compute_pred_sole_spans, extract_dora_atomic_phrases
from voice_annotation.ears_gate import gate_bursts_from_curves
from voice_annotation.pipeline_v2 import assemble_v2_annotation, parse_dora_chunk_details
from voice_annotation.stitcher import cluster_speakers_loobic_consensus, match_clusters_to_roster


class PipelineV2Checks(unittest.TestCase):
    def test_ears_gate_drops_unverified_and_spam_bursts(self):
        pred = (
            "Speaker 1 <0.00–5.00>\n"
            "[SEGMENT CAPTION: Laugh warmly.] "
            "Hello<0.10–0.40> "
            "[VOCAL BURST: 1.00–1.50 | Warm natural chuckle] "
            "[VOCAL BURST: 1.55–1.75 | Rapid spam sniff] "
            "[VOCAL BURST: 3.00–3.40 | Hallucinated cough] "
            "[VOCAL BURST: 4.10–4.13 | Micro click] "
            "world<2.00–2.40>"
        )
        # 50 Hz curves over 5.0 s -> 250 frames; strong burst evidence ONLY around 1.0–1.7 s
        fp = np.zeros(250, dtype=np.float32)
        op = np.zeros(250, dtype=np.float32)
        fp[50:75] = 0.85   # 1.0–1.5 s strong chuckle
        fp[77:88] = 0.45   # 1.55–1.75 s weaker spam (< 0.20 s gap -> NMS drops it)
        cleaned, stats = gate_bursts_from_curves(pred, fp, op, dur_s=5.0)
        self.assertEqual(stats["n_raw_bursts"], 4)
        self.assertEqual(stats["n_kept_bursts"], 1)
        self.assertIn("Warm natural chuckle", cleaned)
        self.assertNotIn("Hallucinated cough", cleaned)
        self.assertNotIn("Micro click", cleaned)
        self.assertNotIn("Rapid spam sniff", cleaned)

    def test_sole_spans_remove_overlaps(self):
        turns = [
            {"start_s": 0.0, "end_s": 5.0, "local_spk": "A"},
            {"start_s": 4.0, "end_s": 8.0, "local_spk": "B"},
        ]
        out = compute_pred_sole_spans(turns)
        self.assertEqual(out[0]["sole_spans"], [(0.0, 4.0)])
        self.assertEqual(out[1]["sole_spans"], [(5.0, 8.0)])
        self.assertTrue(out[0]["has_pred_overlap"])

    def test_dora_phrase_split_on_pause_and_seg_caption(self):
        chunk = {
            "chunk_start_s": 45.0,
            "audio_s": 45.0,
            "prediction": (
                "Speaker 1 <0.00–12.00>\n"
                "[SEGMENT CAPTION: Calm.] Hi<0.20–0.60> there<0.65–1.20> "
                "Wait<3.00–3.50> now<3.55–4.10>\n"
                "[SEGMENT CAPTION: Angry!] Stop<4.30–4.70> it<4.75–5.20>"
            ),
        }
        phrases = extract_dora_atomic_phrases(chunk, pause_thr=0.70, min_dur=0.65)
        self.assertEqual(len(phrases), 3)
        self.assertAlmostEqual(phrases[0]["start_s"], 45.2, places=2)
        self.assertAlmostEqual(phrases[1]["start_s"], 48.0, places=2)
        self.assertAlmostEqual(phrases[2]["start_s"], 49.3, places=2)

    def test_loobic_consensus_separates_clusters_and_respects_cannot_link(self):
        rng = np.random.default_rng(7)
        c1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        c2 = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        c3 = np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        base = np.vstack([c1 + 0.05 * rng.normal(size=(6, 8)), c2 + 0.05 * rng.normal(size=(6, 8)), c3 + 0.05 * rng.normal(size=(6, 8))]).astype(np.float32)
        embs = {"w2v": base, "redim_b6": base, "redim_m_vb2": base, "sim100": base}
        starts = np.arange(18, dtype=np.float32) * 5.0
        ends = starts + 4.0
        gids = cluster_speakers_loobic_consensus(embs, starts, ends, crop_durs=np.full(18, 4.0, dtype=np.float32))
        self.assertEqual(len(set(gids.tolist())), 3)
        self.assertEqual(len(set(gids[:6].tolist())), 1)
        self.assertEqual(len(set(gids[6:12].tolist())), 1)
        self.assertEqual(len(set(gids[12:18].tolist())), 1)

        # Optional roster match identifies Alice & leaves others as Speaker N
        rmap = match_clusters_to_roster(
            embs, gids, np.full(18, 4.0, dtype=np.float32),
            {"Alice": {k: c1.astype(np.float32) for k in embs}},
            threshold=0.5,
        )
        self.assertEqual(rmap[int(gids[0])]["label"], "Alice")
        self.assertTrue(rmap[int(gids[0])]["matched"])
        self.assertFalse(rmap[int(gids[6])]["matched"])

    def test_assemble_v2_annotation_maps_words_captions_and_bursts(self):
        chunks = [
            {
                "chunk_idx": 0,
                "chunk_start_s": 0.0,
                "chunk_end_s": 10.0,
                "audio_s": 10.0,
                "prediction": (
                    "Speaker 1 <0.00–9.00>\n"
                    "[FULL CAPTION: Warm narrator voice.]\n"
                    "[SEGMENT CAPTION: Whisper gently.] Good<0.50–0.90> morning<0.95–1.50> "
                    "[VOCAL BURST: 1.60–2.10 | Soft sigh]\n"
                    "[SEGMENT CAPTION: Reply brightly.] Hey<5.00–5.40> there<5.45–5.90>"
                ),
            }
        ]
        refined_turns = [
            {"start_s": 0.4, "end_s": 2.3, "sole_spans": [(0.4, 2.3)]},
            {"start_s": 4.9, "end_s": 6.1, "sole_spans": [(4.9, 6.1)]},
        ]
        res = assemble_v2_annotation(chunks, refined_turns, np.array([1, 2]), duration_s=10.0)
        self.assertEqual(res["n_speakers"], 2)
        self.assertEqual(res["n_turns"], 2)
        self.assertEqual(res["turns"][0]["speaker"], "Speaker 1")
        self.assertEqual(res["turns"][1]["speaker"], "Speaker 2")
        self.assertEqual(res["turns"][0]["bursts"][0]["description"], "Soft sigh")
        self.assertIn("Whisper gently.", res["inline"])
        self.assertIn("Reply brightly.", res["inline"])

    def test_single_speaker_monologue_stays_k1_and_small_n_edge_cases(self):
        rng = np.random.default_rng(19)
        base_v = np.array([0.8, 0.5, 0.2, 0.1, -0.2, 0.1, 0.0, 0.0], dtype=np.float32)
        solo = np.vstack([base_v + 0.08 * rng.normal(size=8) for _ in range(8)]).astype(np.float32)
        embs = {"w2v": solo, "redim_b6": solo, "redim_m_vb2": solo, "sim100": solo}
        starts = np.arange(8, dtype=np.float32) * 3.0
        ends = starts + 2.2
        gids = cluster_speakers_loobic_consensus(embs, starts, ends)
        self.assertEqual(gids.tolist(), [1] * 8)

        # Empty input (0 turns, e.g. pure music/silence) must not crash
        empty_g = cluster_speakers_loobic_consensus({}, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32))
        self.assertEqual(len(empty_g), 0)

        # N=2 overlapping turns MUST be separated via Cannot-Link
        two = np.vstack([base_v, base_v]).astype(np.float32)
        g_two = cluster_speakers_loobic_consensus(
            {"r34": two}, np.array([0.0, 1.0], dtype=np.float32), np.array([3.0, 4.0], dtype=np.float32)
        )
        self.assertEqual(g_two.tolist(), [1, 2])

    def test_alias_header_pre_segment_words_and_no_cross_speaker_caption_bleed(self):
        chunks = [
            {
                "chunk_idx": 0,
                "chunk_start_s": 0.0,
                "chunk_end_s": 12.0,
                "audio_s": 12.0,
                "prediction": (
                    "Speaker 1 (Alice) <0.00–6.00>\n"
                    "[FULL CAPTION: Panicked human voice.]\n"
                    "Wait<0.10–0.40> up!<0.45–0.80>\n"
                    "[SEGMENT CAPTION: Panic breathlessly.] Oh<1.00–1.50> no<1.60–5.80>\n"
                    "Speaker 2 (Robot) <5.20–10.00>\n"
                    "[FULL CAPTION: Flat robotic synthesizer.]\n"
                    "[SEGMENT CAPTION: Read with robotic detachment.] System<5.30–6.50> ready.<6.60–9.80>"
                ),
            }
        ]
        parsed = parse_dora_chunk_details(chunks[0])
        self.assertEqual([w["word"] for w in parsed["words"]], ["Wait", "up!", "Oh", "no", "System", "ready."])

        refined_turns = [
            {"start_s": 0.0, "end_s": 5.9, "sole_spans": [(0.0, 5.2)]},
            {"start_s": 5.2, "end_s": 10.0, "sole_spans": [(5.9, 10.0)]},
        ]
        res = assemble_v2_annotation(chunks, refined_turns, np.array([1, 2]), duration_s=12.0)
        self.assertEqual(res["n_turns"], 2)
        # Speaker 1 keeps ONLY Panicked caption; Speaker 2 keeps ONLY Robotic caption (zero bleed!)
        self.assertEqual(res["turns"][0]["segment_captions"], ["Panic breathlessly."])
        self.assertEqual(res["turns"][1]["segment_captions"], ["Read with robotic detachment."])


if __name__ == "__main__":
    unittest.main()
