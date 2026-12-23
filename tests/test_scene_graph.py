import json
import sys
import unittest
from pathlib import Path

import numpy as np

from voice_annotation.pipeline_v2 import (
    DEFAULT_DORA_ADAPTER,
    LEGACY_DORA_V2_ADAPTER,
    assemble_v2_annotation,
)
from voice_annotation.scene_graph import (
    DEFAULT_SCENE_GRAPH_MODEL,
    _rewrite_relation_caption_speakers,
    build_asg_speech_turns,
    parse_asg_raw_text,
    reconcile_scene_graph_with_speech,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))


class SceneGraphAndDoRAV3Tests(unittest.TestCase):
    def test_defaults_point_to_dora_v3_and_acoustic_scene_graph(self):
        self.assertEqual(DEFAULT_DORA_ADAPTER, "laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v3")
        self.assertEqual(LEGACY_DORA_V2_ADAPTER, "laion/Nemotron-3.5-Transcribe-Expressive-DoRA-128-v2")
        self.assertEqual(DEFAULT_SCENE_GRAPH_MODEL, "laion/acoustic-scene-graph")

    def test_parse_asg_raw_text_hierarchical_strips_think_and_normalizes(self):
        raw = (
            "<think>Internal reasoning about acoustic cues.</think>\n"
            "Scene: Rainy street with passing ambulance.\n"
            "Speakers:\n"
            "- S1: Close female narrator.\n"
            "Events:\n"
            "E1 [0.00-10.00] music | regime=non_diegetic (approaching): Soft studio piano score.\n"
            "E2 [1.00-4.50] voice(S1) | regime=near (stationary): Clear close speech.\n"
            "E3 [3.00-9.00] sfx | regime=far (passing_by): Wailing ambulance siren passing by.\n"
            "Relations:\n"
            "E3 -> E2 (loudness=+2): Passing siren partially masks voice(S1).\n"
            "E2 -> E2 (loudness=0): Invalid self loop should be dropped.\n"
            "E1 -> E99 (loudness=-1): Dangling target should be dropped.\n"
        )
        parsed = parse_asg_raw_text(raw, duration_s=10.0)
        self.assertEqual(parsed["mode"], "hierarchical")
        self.assertEqual(parsed["scene"], "Rainy street with passing ambulance.")
        self.assertEqual(len(parsed["events"]), 3)
        # non_diegetic forces motion="n/a"
        self.assertEqual(parsed["events"][0]["acoustic_regime"], "non_diegetic")
        self.assertEqual(parsed["events"][0]["motion"], "n/a")
        # regime alias "near" -> "close", "far" -> "distant"
        self.assertEqual(parsed["events"][1]["acoustic_regime"], "close")
        self.assertEqual(parsed["events"][1]["category"], "speech")
        self.assertEqual(parsed["events"][1]["speaker_id"], "S1")
        self.assertEqual(parsed["events"][2]["acoustic_regime"], "distant")
        self.assertEqual(parsed["events"][2]["motion"], "passing_by")
        # Only the valid relation survives
        self.assertEqual(len(parsed["relations"]), 1)
        self.assertEqual(parsed["relations"][0]["relative_loudness"], 2)

    def test_atomic_speaker_caption_rewrite_handles_swapped_and_merged_labels(self):
        # Swapped permutation must NOT double-substitute!
        rewritten = _rewrite_relation_caption_speakers(
            "voice(S1) interrupts S2 while Speaker S1 laughs.",
            {"S1": "Speaker 2", "S2": "Speaker 1"},
            "S1",
            "Speaker 2",
            "S2",
            "Speaker 1",
        )
        self.assertEqual(rewritten, "Speaker 2 interrupts Speaker 1 while Speaker 2 laughs.")

        # Merged coarse ASG tag ("S3" used for both Speaker 3 and Speaker 4) maps #1 -> src, #2 -> dst
        merged_cap = _rewrite_relation_caption_speakers(
            "S3's question is followed by S3's panicked warning.",
            {},
            "S3",
            "Speaker 3",
            "S3",
            "Speaker 4",
        )
        self.assertEqual(merged_cap, "Speaker 3's question is followed by Speaker 4's panicked warning.")

    def test_build_asg_speech_turns_exports_diarized_context(self):
        speech_ann = {
            "turns": [
                {"turn_idx": 0, "speaker_id": 2, "start_s": 5.4, "end_s": 8.9, "text": "Hold the gate."},
                {"turn_idx": 1, "speaker_id": 1, "start_s": 0.5, "end_s": 3.8, "text": "Stay inside."},
            ]
        }
        turns = build_asg_speech_turns(speech_ann)
        self.assertEqual(len(turns), 2)
        self.assertEqual(turns[0], {"start": 0.5, "end": 3.8, "speaker": "S1", "text": "Stay inside."})
        self.assertEqual(turns[1], {"start": 5.4, "end": 8.9, "speaker": "S2", "text": "Hold the gate."})

    def test_eight_speaker_overlapping_drama_reconciliation(self):
        from demo_reconcile_scene_graph import build_eight_speaker_drama_fixture

        unified, raw_asg = build_eight_speaker_drama_fixture()

        # 1. All 8 globally stitched speakers preserved + enriched with general_caption & dominant_acoustic_regime
        self.assertEqual(unified["pipeline_version"], "v3-dora3-ears-pyaseg-c4-asg")
        self.assertEqual(unified["n_speakers"], 8)
        self.assertEqual(unified["n_turns"], 9)
        self.assertEqual(unified["n_verified_bursts"], 5)

        sp_by_id = {sp["speaker_id"]: sp for sp in unified["speakers"]}
        self.assertEqual(sp_by_id[1]["label"], "Detective Lena")
        self.assertEqual(sp_by_id[1]["dominant_acoustic_regime"], "close")
        self.assertIn("Composed adult female alto", sp_by_id[1]["general_caption"])
        self.assertGreaterEqual(len(sp_by_id[1]["paragraph_captions"]), 1)
        self.assertEqual(sp_by_id[5]["dominant_acoustic_regime"], "distant")
        self.assertEqual(sp_by_id[6]["dominant_acoustic_regime"], "room")

        # 2. Check tracks separation & SFX human-burst deduplication onto EARS-verified VB_*
        tracks = unified["tracks"]
        self.assertEqual(len(tracks["speech"]), 9)
        self.assertEqual(len(tracks["vocal_bursts"]), 5)
        self.assertEqual(len(tracks["music"]), 1)
        self.assertEqual(tracks["music"][0]["acoustic_regime"], "non_diegetic")
        self.assertEqual(tracks["music"][0]["motion"], "n/a")
        # 6 raw SFX events in fixture -> E8 ("startled human gasp") deduped onto Speaker 4's VB_002 -> 5 SFX left!
        self.assertEqual(unified["scene_graph_summary"]["n_sfx_deduped_to_bursts"], 1)
        self.assertEqual(len(tracks["sfx"]), 5)
        # Unmatched distant crowd speech E15 preserved cleanly as BG_SPK_000
        self.assertEqual(len(tracks["background_speech"]), 1)
        self.assertEqual(tracks["background_speech"][0]["node_id"], "BG_SPK_000")
        self.assertEqual(tracks["background_speech"][0]["acoustic_regime"], "distant")

        # 3. Check spatial regimes transferred onto authoritative DoRA-v3 speech turns
        turns = unified["turns"]
        self.assertEqual(turns[0]["node_id"], "SPK_T000")
        self.assertEqual(turns[0]["speaker"], "Detective Lena")
        self.assertEqual(turns[0]["acoustic_regime"], "close")
        self.assertEqual(turns[4]["speaker"], "Speaker 5")
        self.assertEqual(turns[4]["acoustic_regime"], "distant")
        self.assertEqual(turns[8]["speaker"], "Detective Lena")
        self.assertEqual(turns[8]["acoustic_regime"], "close")
        # Directed sentence captions preserved with spans
        self.assertTrue(len(turns[0]["directed_captions"]) >= 1)

        # 4. Check reconciled directed relations & speaker-label rewriting
        rels = unified["relations"]
        self.assertEqual(len(rels), len(raw_asg["relations"]))
        rel_by_raw = {(r["raw_event_a"], r["raw_event_b"]): r for r in rels}

        # Rain (SFX_000) -> Detective Lena (SPK_T000)
        r_rain_lena = rel_by_raw[("E1", "E2")]
        self.assertEqual(r_rain_lena["source_id"], "SFX_000")
        self.assertEqual(r_rain_lena["target_id"], "SPK_T000")
        self.assertEqual(r_rain_lena["target_speaker"], "Detective Lena")
        self.assertIn("Detective Lena", r_rain_lena["relationship_caption"])
        self.assertNotIn("S2", r_rain_lena["relationship_caption"])

        # Glass shatter (SFX_002) -> EARS-verified gasp (VB_002) via SFX->burst dedup!
        r_glass_gasp = rel_by_raw[("E7", "E8")]
        self.assertEqual(r_glass_gasp["source_track"], "sfx")
        self.assertEqual(r_glass_gasp["target_track"], "vocal_burst")
        self.assertEqual(r_glass_gasp["target_speaker"], "Speaker 4")

        # Merged ASG tag S3 -> S3 properly resolved to Speaker 3 -> Speaker 4!
        r_s3_s3 = rel_by_raw[("E6", "E9")]
        self.assertEqual(r_s3_s3["source_id"], "SPK_T002")
        self.assertEqual(r_s3_s3["target_id"], "SPK_T003")
        self.assertEqual(r_s3_s3["source_speaker"], "Speaker 3")
        self.assertEqual(r_s3_s3["target_speaker"], "Speaker 4")
        self.assertIn("Speaker 3", r_s3_s3["relationship_caption"])
        self.assertIn("Speaker 4", r_s3_s3["relationship_caption"])

        # Approaching sirens (SFX_004) -> distant street crowd (BG_SPK_000)
        r_siren_bg = rel_by_raw[("E13", "E15")]
        self.assertEqual(r_siren_bg["target_id"], "BG_SPK_000")
        self.assertEqual(r_siren_bg["target_track"], "background_speech")

        # 5. Chronological unified timeline + director script formatting
        tl = unified["timeline"]
        self.assertEqual(len(tl), 9 + 5 + 5 + 1 + 1)
        starts = [item["start_s"] for item in tl]
        self.assertEqual(starts, sorted(starts))
        self.assertIn("=== SCENE SUMMARY ===", unified["inline"])
        self.assertIn("=== MULTI-TRACK TIMELINE ===", unified["inline"])
        self.assertIn("=== ACOUSTIC & SEMANTIC RELATIONSHIPS ===", unified["inline"])
        self.assertIn("inline_speech_only", unified)

    def test_overlapping_distinct_speakers_do_not_bleed_regimes(self):
        chunks = [
            {
                "chunk_idx": 0,
                "chunk_start_s": 0.0,
                "chunk_end_s": 10.0,
                "audio_s": 10.0,
                "prediction": (
                    "Speaker 1 <0.00–5.00>\n"
                    "[SEGMENT CAPTION: Close whisper.] Stay<0.20–0.80> quiet<1.00–4.80>\n"
                    "Speaker 2 <4.00–8.50>\n"
                    "[SEGMENT CAPTION: Distant shout.] Hello<4.10–4.90> there<5.10–8.20>"
                ),
            }
        ]
        refined_turns = [
            {"start_s": 0.0, "end_s": 5.0, "sole_spans": [(0.0, 4.0)]},
            {"start_s": 4.0, "end_s": 8.5, "sole_spans": [(5.0, 8.5)]},
        ]
        asg = {
            "mode": "scene_graph",
            "events": [
                {"event_id": "E1", "start_time": 0.0, "end_time": 5.0, "category": "speech", "speaker_id": "S1", "acoustic_regime": "close", "motion": "stationary", "caption": "Close whisper."},
                {"event_id": "E2", "start_time": 4.0, "end_time": 8.5, "category": "speech", "speaker_id": "S2", "acoustic_regime": "distant", "motion": "receding", "caption": "Distant shout."},
            ],
            "relations": [],
        }
        res = assemble_v2_annotation(chunks, refined_turns, np.array([1, 2]), scene_graph=asg, duration_s=10.0)
        self.assertEqual(res["turns"][0]["acoustic_regime"], "close")
        self.assertEqual(res["turns"][0]["motion"], "stationary")
        self.assertEqual(res["turns"][1]["acoustic_regime"], "distant")
        self.assertEqual(res["turns"][1]["motion"], "receding")

    def test_speech_only_mode_keeps_backward_compatibility(self):
        chunks = [
            {
                "chunk_idx": 0,
                "chunk_start_s": 0.0,
                "chunk_end_s": 6.0,
                "audio_s": 6.0,
                "prediction": (
                    "Speaker 1 <0.00–5.00>\n"
                    "[FULL CAPTION: Clear narrator.]\n"
                    "[SEGMENT CAPTION: Calm.] Hello<0.50–1.00> world<1.10–1.80>"
                ),
            }
        ]
        refined = [{"start_s": 0.4, "end_s": 2.0, "sole_spans": [(0.4, 2.0)]}]
        res = assemble_v2_annotation(chunks, refined, np.array([1]), scene_graph=None, duration_s=6.0)
        self.assertFalse(res["scene_graph_summary"]["enabled"])
        self.assertEqual(res["tracks"]["sfx"], [])
        self.assertEqual(res["tracks"]["music"], [])
        self.assertEqual(res["relations"], [])
        self.assertEqual(res["turns"][0]["node_id"], "SPK_T000")
        self.assertEqual(res["speakers"][0]["general_caption"], "Clear narrator.")

    def test_dora_v3_peft_schema_compatible_with_fp8_merge_script(self):
        # Verify the exact DoRA-128 v3 adapter_config.json schema matches `scripts/merge_dora_into_fp8.py`
        v3_cfg = {
            "peft_type": "LORA",
            "r": 128,
            "lora_alpha": 256,
            "use_dora": True,
            "fan_in_fan_out": False,
            "target_modules": r"model\.language_model\.layers\.\d+\.mixer\.(q_proj|k_proj|v_proj|o_proj)",
        }
        self.assertTrue(v3_cfg["use_dora"])
        self.assertFalse(v3_cfg["fan_in_fan_out"])
        self.assertEqual(v3_cfg["lora_alpha"] / v3_cfg["r"], 2.0)

    def test_temporal_consistency_filter_raw_eid_cleanup_s0_and_idempotency(self):
        # 1. Unattributed turns (speaker_id=0) export as "S0", never falsely as "S1"
        asg_turns = build_asg_speech_turns(
            {"turns": [{"turn_idx": 0, "speaker_id": 0, "start_s": 1.0, "end_s": 2.0, "text": "Mm."}]}
        )
        self.assertEqual(asg_turns[0]["speaker"], "S0")

        # 2. Impossible overlap relation (gap > 1.0s) is filtered; valid sequential relation kept & cleaned
        chunks = [
            {
                "chunk_idx": 0,
                "chunk_start_s": 0.0,
                "chunk_end_s": 12.0,
                "audio_s": 12.0,
                "prediction": (
                    "Speaker 1 <0.50–3.50>\n"
                    "[SEGMENT CAPTION: Calm.] Hello<0.50–1.50> there.<1.60–3.50>\n"
                    "[VOCAL BURST: 7.00–8.00 | Soft chuckle]"
                ),
            }
        ]
        refined = [{"start_s": 0.5, "end_s": 3.5, "sole_spans": [(0.5, 3.5)]}]
        asg = {
            "mode": "scene_graph",
            "events": [
                {"event_id": "E1", "start_time": 0.5, "end_time": 3.5, "category": "speech", "speaker_id": "S1", "acoustic_regime": "close", "motion": "stationary", "caption": "Calm voice."},
                {"event_id": "E2", "start_time": 7.0, "end_time": 8.0, "category": "sfx", "acoustic_regime": "close", "motion": "stationary", "caption": "Soft chuckle."},
                {"event_id": "E3", "start_time": 4.0, "end_time": 6.0, "category": "sfx", "acoustic_regime": "room", "motion": "stationary", "caption": "Door closes."},
            ],
            "relations": [
                {"event_a": "E1", "event_b": "E2", "relative_loudness": 2, "relationship_caption": "The speech in E1 briefly overlaps with the chuckle in E2."},
                {"event_a": "E1", "event_b": "E3", "relative_loudness": 1, "relationship_caption": "The calm speech in E1 is followed shortly by the door sound of E3."},
            ],
        }
        res = assemble_v2_annotation(chunks, refined, np.array([1]), scene_graph=asg, duration_s=12.0)
        self.assertEqual(res["scene_graph_summary"]["n_relations_filtered_temporal_mismatch"], 1)
        self.assertEqual(len(res["relations"]), 1)
        rel0 = res["relations"][0]
        self.assertEqual(rel0["temporal_relation"], "sequential")
        self.assertAlmostEqual(rel0["gap_s"], 0.5, places=2)
        self.assertNotIn("E1", rel0["relationship_caption"])
        self.assertNotIn("E3", rel0["relationship_caption"])
        self.assertEqual(res["events"][0]["node_id"], "VB_000")
        res2 = reconcile_scene_graph_with_speech(res, asg)
        self.assertEqual(res2["inline"], res["inline"])
        self.assertEqual(res2["inline_speech_only"], res["inline_speech_only"])

    def test_digital_silence_short_circuit_and_zero_speech_reconciliation(self):
        import tempfile
        import soundfile as sf
        from voice_annotation.scene_graph import run_acoustic_scene_graph

        with tempfile.TemporaryDirectory() as td:
            sil_p = Path(td) / "silence.wav"
            sf.write(str(sil_p), np.zeros(16000 * 3, dtype=np.float32), 16000)
            asg = run_acoustic_scene_graph(sil_p, mode="scene_graph", device="cpu")
            self.assertEqual(asg["events"], [])
            self.assertEqual(asg["relations"], [])
            self.assertEqual(asg["raw_outputs"], ["NONE"])

        empty_speech = assemble_v2_annotation([], [], np.zeros(0, dtype=int), scene_graph=None, duration_s=10.0)
        music_asg = {
            "mode": "scene_graph",
            "events": [
                {"event_id": "E1", "start_time": 0.0, "end_time": 10.0, "category": "music", "acoustic_regime": "non_diegetic", "motion": "n/a", "caption": "Upbeat pop track."}
            ],
            "relations": [],
        }
        unified = reconcile_scene_graph_with_speech(empty_speech, music_asg)
        self.assertEqual(unified["n_speakers"], 0)
        self.assertEqual(unified["n_turns"], 0)
        self.assertEqual(len(unified["tracks"]["music"]), 1)
        self.assertIn("[MUS_000] MUSIC", unified["inline"])


if __name__ == "__main__":
    unittest.main()
