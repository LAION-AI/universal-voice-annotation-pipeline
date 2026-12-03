"""One inference stage on one GPU; stage processes can use separate environments."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from .core import KINDS, cache_file, load, manifest, save


def stage(name, cfg):
    if name == "asr":
        from .asr import Transcriber

        return Transcriber(cfg)
    if name == "ears":
        from .ears import Detector

        return Detector(cfg)
    if name == "speakers":
        from .speakers import Ensemble

        return Ensemble(cfg)
    from .captions import Captioner

    return Captioner(cfg)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=KINDS)
    p.add_argument("manifest", type=Path)
    p.add_argument("config", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--batch-seconds", type=float, default=100)
    p.add_argument("--min-segment", type=float, default=2)
    p.add_argument("--window", type=float, default=30)
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world", type=int, default=1)
    args = p.parse_args()
    if not (
        0 <= args.rank < args.world
        and args.batch >= 1
        and args.group >= 1
        and args.batch_seconds > 0
        and 5 <= args.window <= 45
        and 1.5 <= args.min_segment <= 2
    ):
        p.error(
            "Invalid rank, batching limit, window (5–45 s) or minimum segment (1.5–2 s)"
        )
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for model inference")
    cfg = load(args.config)
    rows = manifest(args.manifest)[args.rank :: args.world]
    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.stage}-{args.rank}"
    # A recorded signature prevents silently mixing revisions, inputs or run settings on restart.
    import os

    def signature(path):
        st = path.stat()
        return [str(path), st.st_size, st.st_mtime_ns]

    params = dict(
        settings={
            k: str(v)
            for k, v in vars(args).items()
            if k not in ("out", "manifest", "config")
        },
        config=cfg,
        inputs=[
            [
                r["id"],
                signature(r["audio"]),
                {a: signature(b) for a, b in r["roster"].items()},
            ]
            for r in rows
        ],
        code={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in Path(__file__).parent.glob("*.py")
            if f.name in ("core.py", args.stage + ".py", "worker.py", "verification.py")
        },
    )
    finger = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()
    marker = args.out / "signatures" / (tag + ".json")
    if marker.is_file() and load(marker)["digest"] != finger:
        raise RuntimeError(
            f"Changed inputs, model configuration or code for {tag}; select a fresh output directory"
        )
    save(marker, {"digest": finger})
    pending = [
        r for r in rows if not cache_file(args.out, args.stage, r["id"]).exists()
    ]
    if not pending:
        return
    t0 = time.perf_counter()
    model = stage(args.stage, cfg)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    measured = []
    for i in range(0, len(pending), args.group):
        group = pending[i : i + args.group]
        start = time.perf_counter()
        values = model.process(group, args)
        torch.cuda.synchronize()
        for row in group:
            save(cache_file(args.out, args.stage, row["id"]), values[row["id"]])
        measured.append(dict(records=len(group), seconds=time.perf_counter() - start))
    receipt = dict(
        stage=args.stage,
        recordings=len(pending),
        load_seconds=t1 - t0,
        groups=measured,
        stage_seconds=time.perf_counter() - t0,
        gpu=torch.cuda.get_device_name(),
        peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
        torch=torch.__version__,
        batch=args.batch,
        batch_seconds=args.batch_seconds,
    )
    save(args.out / "timing" / (tag + f"-{time.time_ns()}.json"), receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
