"""Unified CLI for the Universal Voice & Acoustic Scene Annotation Pipeline.

Default (5-Stage 60-Minute Pipeline — DoRA-128 v3 + EARS + C4 + LAION Acoustic Scene Graph):
    voice-annotate --audio recording_60m.flac --out runs/out/

Speech-Only Mode (skip Stage 5 Acoustic Scene Graph):
    voice-annotate --audio recording_60m.flac --out runs/out/ --no-scene-graph

Legacy (v1 Modular Pipeline — Base Nemotron + 4-Branch Verifier + EARS + MOSS-Audio-8B):
    voice-annotate legacy manifest.jsonl weights/models.json runs/out/ [legacy flags...]
    # (Backwards-compatible: calling with 3 positional args automatically dispatches to legacy!)
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import List, Optional

from .core import KINDS, manifest, save
from .finish import join
from .pipeline_v2 import run_v2_cli


def run_legacy_cli(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(
        prog="voice-annotate legacy",
        description="Legacy v1 Modular Pipeline: Base Nemotron + 4-WeSpeaker Verifier + EARS + MOSS-Audio-8B.",
    )
    p.add_argument("manifest", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--gpus", default="0", help="Comma-separated visible CUDA device IDs or UUIDs")
    p.add_argument("--asr-python", default=sys.executable, help="Python executable for ASR, Ears and speaker verification")
    p.add_argument("--moss-python", default=sys.executable, help="Python executable for MOSS captions")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--batch-seconds", type=float, default=100)
    p.add_argument("--min-segment", type=float, default=2)
    p.add_argument("--window", type=float, default=30)
    p.add_argument("--group", type=int, default=8)
    a = p.parse_args(argv)
    rows = manifest(a.manifest)
    devices = a.gpus.split(",")
    if len(set(devices)) != len(devices) or any(not v for v in devices):
        p.error("GPU device IDs must be unique")
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        visible = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        translated = []
        for device in devices:
            if device.isdigit() and int(device) < len(visible):
                translated.append(visible[int(device)])
            elif device in visible and device.startswith(("GPU-", "MIG-")):
                translated.append(device)
            else:
                p.error("Requested device is outside CUDA_VISIBLE_DEVICES")
        devices = translated
    devices = devices[: len(rows)]
    start = time.monotonic()
    timing = {}
    previous = any((a.output / "stages").glob("*/*.json"))
    for stage in KINDS:
        t = time.monotonic()

        def run(pair):
            rank, device = pair
            exe = a.moss_python if stage == "captions" else a.asr_python
            cmd = [
                exe,
                "-m",
                "voice_annotation.worker",
                stage,
                str(a.manifest.absolute()),
                str(a.config.absolute()),
                str(a.output.absolute()),
                "--rank",
                str(rank),
                "--world",
                str(len(devices)),
            ]
            for k in ("batch", "batch_seconds", "min_segment", "window", "group"):
                cmd.extend(["--" + k.replace("_", "-"), str(getattr(a, k))])
            subprocess.run(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": device}, check=True)

        with concurrent.futures.ThreadPoolExecutor(len(devices)) as pool:
            list(pool.map(run, enumerate(devices)))
        timing[stage] = time.monotonic() - t
    duration = 0.0
    turns = 0
    events = 0
    for row in rows:
        rec = join(row, a.output)
        duration += rec["duration"]
        turns += len(rec["turns"])
        events += len(rec["events"])
    wall = time.monotonic() - start
    report = dict(
        recordings=len(rows),
        audio_seconds=duration,
        gpus=len(devices),
        wall_seconds=wall,
        stage_wall_seconds=timing,
        turns=turns,
        bursts=events,
        resumed=previous,
        audio_hours_per_wall_hour=None if previous else duration / wall,
        real_time_factor=None if previous else wall / duration,
    )
    save(a.output / "run.json", report)
    print(json.dumps(report), flush=True)


def main(argv: Optional[List[str]] = None) -> None:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "legacy":
        run_legacy_cli(args[1:])
        return
    if args and args[0] == "v2":
        run_v2_cli(args[1:])
        return
    # Backwards compatibility: if first arg is a positional manifest path (not a flag), route to legacy
    if args and not args[0].startswith("-"):
        run_legacy_cli(args)
        return
    run_v2_cli(args)


if __name__ == "__main__":
    main()
