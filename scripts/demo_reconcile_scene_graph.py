#!/usr/bin/env python3
"""Runnable CPU Demo: 8-Speaker Overlapping Audio-Drama Reconciliation (Stages 1–4 + Stage 5 ASG).

Demonstrates how `voice_annotation` fuses:
  - Stage 1–4 (`Nemotron-3.5 DoRA-128 v3 + EARS-Medium Gate + PyAnnote 3.1 + Round-4 C4`):
      8 globally consistent speakers (2 matched to enrollment roster + 6 discovered `Speaker 3..8`),
      word-level timestamps, `[FULL CAPTION]` speaker profiles, `[SEGMENT CAPTION]` directed captions,
      and EARS-verified `[VOCAL BURST]` events.
  - Stage 5 (`laion/acoustic-scene-graph`, `mode="hierarchical"`):
      Soundscapes, SFX, music underscore, physical acoustic regimes (`close`, `room`, `distant`,
      `non_diegetic`), radial motion (`stationary`, `approaching`, `receding`, `passing_by`, `n/a`),
      and directed semantic/causal/relative-loudness (`-3..+3`) relationships — even when standalone
      ASG uses permuted/merged speaker IDs (`S1..S5`).

Usage:
    python scripts/demo_reconcile_scene_graph.py \
      --out-json examples/unified_multitrack_example.json \
      --out-txt examples/unified_multitrack_example.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np

from voice_annotation.pipeline_v2 import (
    DEFAULT_BASE_MODEL,
    DEFAULT_DORA_ADAPTER,
    assemble_v2_annotation,
)
from voice_annotation.scene_graph import (
    DEFAULT_SCENE_GRAPH_MODEL,
    parse_asg_raw_text,
)


def build_eight_speaker_drama_fixture() -> Tuple[dict, dict]:
    """Return `(unified_annotation, raw_asg_dict)` for a realistic 45 s 8-speaker overlapping scene."""
    chunks = [
        {
            "chunk_idx": 0,
            "chunk_start_s": 0.0,
            "chunk_end_s": 45.0,
            "audio_s": 45.0,
            "prediction": (
                "Speaker 1 <0.50–6.20>\n"
                "[FULL CAPTION: Composed adult female alto speaking in a crisp, measured cadence close to the mic.]\n"
                "[SEGMENT CAPTION: Open the briefing calmly while rain taps outside.] "
                "Everyone<0.60–1.10> stay<1.15–1.50> inside<1.55–2.05> until<2.10–2.45> the<2.50–2.65> perimeter<2.70–3.35> clears.<3.40–4.05> "
                "[VOCAL BURST: 4.20–4.75 | Controlled steady exhalation sigh]\n"
                "Speaker 2 <5.40–10.80>\n"
                "[FULL CAPTION: Low gravelly adult male baritone speaking in an urgent, hushed tone.]\n"
                "[SEGMENT CAPTION: Whisper an urgent warning over the rising score.] "
                "Lena,<5.50–5.95> somebody<6.05–6.65> just<6.70–7.00> forced<7.05–7.50> the<7.55–7.70> north<7.75–8.15> gate.<8.20–8.75>\n"
                "Speaker 3 <10.20–14.80>\n"
                "[FULL CAPTION: Energetic young adult male tenor speaking from mid-room distance.]\n"
                "[SEGMENT CAPTION: Call out nervously across the hallway.] "
                "Did<10.30–10.55> you<10.60–10.80> hear<10.85–11.15> that<11.20–11.50> door?<11.55–12.00> "
                "[VOCAL BURST: 12.15–12.75 | Short nervous chuckle]\n"
                "Speaker 4 <14.40–19.20>\n"
                "[FULL CAPTION: Bright young adult female soprano with shaky, heightened breath support.]\n"
                "[SEGMENT CAPTION: React in sudden shock right after glass shatters.] "
                "[VOCAL BURST: 14.55–15.10 | Sharp startled gasp] "
                "Watch<15.20–15.65> out,<15.70–16.05> the<16.10–16.25> window!<16.30–17.05>\n"
                "Speaker 5 <18.50–23.60>\n"
                "[FULL CAPTION: Older adult male bass speaking firmly from the far end of the corridor.]\n"
                "[SEGMENT CAPTION: Shout an authoritative command from down the hall.] "
                "Lock<18.70–19.10> the<19.15–19.30> archive<19.35–19.95> room<20.00–20.40> right<20.45–20.80> now!<20.85–21.45>\n"
                "Speaker 6 <23.80–28.60>\n"
                "[FULL CAPTION: Warm middle-aged female mezzo-soprano with a soft, trembling delivery.]\n"
                "[SEGMENT CAPTION: Speak tearfully while trying to steady her breathing.] "
                "We<24.00–24.25> can't<24.30–24.70> leave<24.75–25.10> him<25.15–25.45> out<25.50–25.80> there.<25.85–26.40> "
                "[VOCAL BURST: 26.55–27.35 | Quiet trembling sob]\n"
                "Speaker 7 <28.20–33.40>\n"
                "[FULL CAPTION: Crisp young adult male baritone speaking quickly over a handheld radio.]\n"
                "[SEGMENT CAPTION: Deliver a clipped tactical update.] "
                "Unit<28.40–28.80> four<28.85–29.20> is<29.25–29.45> two<29.50–29.80> blocks<29.85–30.35> away.<30.40–30.95>\n"
                "Speaker 8 <33.10–38.40>\n"
                "[FULL CAPTION: Raspy older female contralto with a dry, sardonic inflection.]\n"
                "[SEGMENT CAPTION: Mutter skeptically under her breath.] "
                "[VOCAL BURST: 33.25–33.75 | Dry throat-clearing cough] "
                "Just<33.90–34.25> in<34.30–34.50> time,<34.55–35.05> as<35.10–35.30> usual.<35.35–36.05>\n"
                "Speaker 1 <38.60–43.20>\n"
                "[FULL CAPTION: Composed adult female alto speaking in a crisp, measured cadence close to the mic.]\n"
                "[SEGMENT CAPTION: Close the exchange with firm resolve.] "
                "Move<38.80–39.20> to<39.25–39.45> the<39.50–39.65> stairwell,<39.70–40.45> everyone.<40.50–41.30>"
            ),
        }
    ]

    # Stage 3+4 globally clustered refined turns for 8 distinct speakers (with realistic overlaps!)
    refined_turns = [
        {"start_s": 0.50, "end_s": 4.90, "sole_spans": [(0.50, 4.90)]},     # Spk 1 (Detective Lena)
        {"start_s": 5.40, "end_s": 9.10, "sole_spans": [(5.40, 9.10)]},     # Spk 2 (Marcus)
        {"start_s": 10.20, "end_s": 13.00, "sole_spans": [(10.20, 13.00)]}, # Spk 3
        {"start_s": 14.40, "end_s": 17.30, "sole_spans": [(14.40, 17.30)]}, # Spk 4
        {"start_s": 18.50, "end_s": 21.80, "sole_spans": [(18.50, 21.80)]}, # Spk 5
        {"start_s": 23.80, "end_s": 27.60, "sole_spans": [(23.80, 27.60)]}, # Spk 6
        {"start_s": 28.20, "end_s": 31.30, "sole_spans": [(28.20, 31.30)]}, # Spk 7
        {"start_s": 33.10, "end_s": 36.40, "sole_spans": [(33.10, 36.40)]}, # Spk 8
        {"start_s": 38.60, "end_s": 41.60, "sole_spans": [(38.60, 41.60)]}, # Spk 1 returns!
    ]
    global_ids = np.array([1, 2, 3, 4, 5, 6, 7, 8, 1], dtype=int)

    speaker_map = {
        1: {"label": "Detective Lena", "matched": True, "score": 0.78},
        2: {"label": "Marcus", "matched": True, "score": 0.74},
        3: {"label": "Speaker 3", "matched": False, "score": 0.19},
        4: {"label": "Speaker 4", "matched": False, "score": 0.14},
        5: {"label": "Speaker 5", "matched": False, "score": 0.17},
        6: {"label": "Speaker 6", "matched": False, "score": 0.12},
        7: {"label": "Speaker 7", "matched": False, "score": 0.21},
        8: {"label": "Speaker 8", "matched": False, "score": 0.15},
    }

    ears_stats = [
        {"n_raw_bursts": 7, "n_kept_bursts": 5, "n_dropped_bursts": 2}
    ]

    # Stage 5 `laion/acoustic-scene-graph` output (hierarchical format) with intentionally
    # coarse/permuted standalone speaker IDs (e.g., S2 = Detective Lena, S1 = Marcus,
    # S3 merged across Speakers 3 & 4, S9 = distant street crowd) to verify overlap reconciliation!
    asg_raw_text = """
Scene: Tense indoor nighttime investigation during a rainstorm as a door slams, glass shatters nearby, and distant sirens approach outside over a non-diegetic suspense cello score.
Speakers:
- S2: Close calm female voice near the microphone.
- S1: Close hushed male voice.
- S3: Mid-room younger voices reacting sharply.
- S4: Distant echoing male voice down a hallway.
Events:
E1 [0.00-44.80] sfx | regime=room (stationary): Steady rain pattering against tall glass windows in a quiet stone hallway.
E2 [0.55-4.80] voice(S2) | regime=close (stationary): Calm adult female voice issuing instructions close to the microphone.
E3 [4.90-18.00] music | regime=non_diegetic (n/a): Low suspenseful cello and muted synthesizer pulse underscore.
E4 [5.45-9.00] voice(S1) | regime=close (stationary): Hushed male voice whispering an urgent warning.
E5 [9.60-10.35] sfx | regime=room (stationary): Heavy wooden door slamming shut with a resonant indoor thud.
E6 [10.25-12.85] voice(S3) | regime=room (stationary): Nervous male voice calling out from mid-room distance.
E7 [13.90-14.65] sfx | regime=close (stationary): Sharp crash of a glass windowpane shattering nearby.
E8 [14.50-15.15] sfx | regime=close (stationary): Brief startled human gasp right after the glass breaks.
E9 [14.60-17.20] voice(S3) | regime=close (stationary): Shaky female voice shouting a warning about the window.
E10 [18.55-21.75] voice(S4) | regime=distant (stationary): Authoritative male voice echoing from down a reverberant corridor.
E11 [21.50-24.20] sfx | regime=room (receding): Rapid leather footsteps hurrying away down the stone hallway.
E12 [23.85-27.50] voice(S5) | regime=room (stationary): Soft tearful female voice speaking in the room.
E13 [27.00-38.50] sfx | regime=distant (approaching): Emergency police sirens wailing and growing louder outside in the rain.
E14 [28.25-31.20] voice(S6) | regime=close (stationary): Band-limited male voice speaking over a close handheld radio.
E15 [31.60-32.95] voice(S9) | regime=distant (stationary): Muffled indistinct crowd shouts outside on the wet street.
E16 [33.15-36.35] voice(S7) | regime=room (stationary): Dry raspy female voice muttering skeptically.
E17 [38.65-41.55] voice(S2) | regime=close (stationary): Firm female voice giving a final directive close to the microphone.
Relations:
E1 -> E2 (loudness=-2): Steady window rain stays softly in the background beneath voice(S2).
E3 -> E4 (loudness=-1): The non-diegetic cello pulse swells softly underneath S1's hushed warning.
E5 -> E6 (loudness=+2): The loud slamming door directly startles S3 into calling out across the room.
E7 -> E8 (loudness=+2): The close shattering glass immediately triggers the startled gasp.
E7 -> E9 (loudness=+1): The shattering glass precedes and causes S3's panicked warning.
E6 -> E9 (loudness=0): S3's nervous question is followed by S3's alarmed cry after the crash.
E10 -> E11 (loudness=+1): Following S4's distant command, hurried footsteps recede down the corridor.
E13 -> E14 (loudness=-1): Approaching exterior sirens rise in the distance while S6 reports over the radio.
E13 -> E15 (loudness=+2): The approaching sirens overpower muffled crowd shouts outside on the street.
E17 -> E1 (loudness=+2): voice(S2) speaks clearly in the foreground over the continuing rain.
"""
    raw_asg = parse_asg_raw_text(asg_raw_text, duration_s=45.0)

    unified = assemble_v2_annotation(
        chunks,
        refined_turns,
        global_ids,
        ears_stats=ears_stats,
        speaker_map=speaker_map,
        scene_graph=raw_asg,
        scene_graph_model=DEFAULT_SCENE_GRAPH_MODEL,
        duration_s=45.0,
        metadata={
            "audio": "demo_8spk_rainstorm_drama_45s.flac",
            "base_model": DEFAULT_BASE_MODEL,
            "adapter": DEFAULT_DORA_ADAPTER,
            "boundary_mode": "pyannote",
            "embedder": "c4",
            "scene_graph_enabled": True,
            "scene_graph_model": DEFAULT_SCENE_GRAPH_MODEL,
            "scene_graph_mode": "hierarchical",
            "note": "Synthetic 8-speaker multi-track fixture demonstrating Stage 1–4 + Stage 5 overlap reconciliation.",
        },
    )
    return unified, raw_asg


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a unified 8-speaker multi-track + Acoustic Scene Graph example.")
    ap.add_argument("--out-json", type=Path, default=Path("examples/unified_multitrack_example.json"))
    ap.add_argument("--out-txt", type=Path, default=Path("examples/unified_multitrack_example.txt"))
    args = ap.parse_args()

    unified, _ = build_eight_speaker_drama_fixture()
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_txt.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(unified, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out_txt.write_text(unified["inline"] + "\n", encoding="utf-8")

    sg = unified["scene_graph_summary"]
    print(
        json.dumps(
            {
                "out_json": str(args.out_json),
                "out_txt": str(args.out_txt),
                "pipeline_version": unified["pipeline_version"],
                "n_speakers": unified["n_speakers"],
                "n_turns": unified["n_turns"],
                "n_verified_bursts": unified["n_verified_bursts"],
                "n_sfx": sg["n_sfx"],
                "n_music": sg["n_music"],
                "n_background_speech": sg["n_background_speech"],
                "n_sfx_deduped_to_bursts": sg["n_sfx_deduped_to_bursts"],
                "n_relations_reconciled": sg["n_relations_reconciled"],
                "asg_speaker_mapping": sg["asg_speaker_mapping"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
