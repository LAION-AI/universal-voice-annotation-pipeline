"""Run all annotation stages on a JSONL manifest. One independent worker per GPU."""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from .core import KINDS, manifest, save
from .finish import join


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--gpus", default="0", help="Comma-separated visible CUDA device IDs or UUIDs"
    )
    p.add_argument(
        "--asr-python",
        default=sys.executable,
        help="Python executable or environment wrapper for ASR, Ears and speaker verification",
    )
    p.add_argument(
        "--moss-python",
        default=sys.executable,
        help="Python executable or wrapper for MOSS",
    )
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--batch-seconds", type=float, default=100)
    p.add_argument("--min-segment", type=float, default=2)
    p.add_argument("--window", type=float, default=30)
    p.add_argument("--group", type=int, default=8)
    a = p.parse_args()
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
            subprocess.run(
                cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": device}, check=True
            )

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


if __name__ == "__main__":
    main()
