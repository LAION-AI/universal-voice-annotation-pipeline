"""Find authorized study inputs in local Parquet shards by decoded PCM hash."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import pyarrow.parquet as pq
import soundfile as sf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parquet", type=Path)
    p.add_argument("audio", type=Path)
    args = p.parse_args()
    checks = json.loads(
        (
            Path(__file__).resolve().parents[1] / "experiments/source-pcm-sha256.json"
        ).read_text()
    )
    by_hash = {h: k for k, h in checks.items()}
    found = set()
    args.audio.mkdir(exist_ok=True, parents=True)
    for shard in sorted(args.parquet.rglob("*.parquet")):
        pf = pq.ParquetFile(shard)
        if "audio" not in pf.schema_arrow.names:
            continue
        for batch in pf.iter_batches(columns=["audio"], batch_size=32):
            for row in batch.to_pylist():
                item = row["audio"]
                if not item or not item.get("bytes"):
                    continue
                x, rate = sf.read(io.BytesIO(item["bytes"]), dtype="int16")
                if rate != 16000 or x.ndim != 1:
                    continue
                digest = hashlib.sha256(x.astype("<i2").tobytes()).hexdigest()
                key = by_hash.get(digest)
                if key and key not in found:
                    sf.write(args.audio / (key + ".flac"), x, rate, subtype="PCM_16")
                    found.add(key)
    missing = set(checks) - found
    print(f"Matched {len(found)} of {len(checks)} source clips.")
    if missing:
        raise SystemExit(f"{len(missing)} required PCM hashes were absent.")


if __name__ == "__main__":
    main()
