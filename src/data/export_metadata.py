"""Export the text columns of one AfriSpeech split to a CSV, without downloading audio (PLAN D1).

Parquet stores data column by column, so we read only the small text columns and skip `audio`.
Same dataset and reading approach as src/models/transcribe.py (ADR-2: evie-8/afrispeech-200).

Example (writes to the git-ignored root data/ folder):
  PYTHONPATH=src python -m data.export_metadata --split dev --out data/dev-metadata.csv
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

DATASET = "evie-8/afrispeech-200"
METADATA_COLUMNS = ["audio_id", "transcript", "accent", "domain", "duration"]
CSV_FIELDS = METADATA_COLUMNS + ["source_file"]


def read_metadata(source: Any, source_file: str) -> list[dict[str, Any]]:
    """Text columns of one parquet file (path or open file), tagged with the file it came from."""
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(source)
    # pyarrow silently skips unknown columns, so check ourselves: a renamed column must fail loudly.
    missing = [name for name in METADATA_COLUMNS if name not in parquet.schema_arrow.names]
    if missing:
        raise ValueError(f"{source_file} is missing columns {missing}")
    rows = parquet.read(columns=METADATA_COLUMNS).to_pylist()
    for row in rows:
        row["source_file"] = source_file
    return rows


def list_split_files(split: str) -> list[str]:
    """Parquet files of one split on the Hub, e.g. ['data/dev-00000-of-00006.parquet', ...]."""
    from huggingface_hub import HfFileSystem

    prefix = f"datasets/{DATASET}/"
    paths = HfFileSystem().glob(f"{prefix}data/{split}-*.parquet")
    return sorted(path.removeprefix(prefix) for path in paths)


def export_split(split: str, out_csv: Path) -> int:
    from huggingface_hub import HfFileSystem

    files = list_split_files(split)
    if not files:
        raise ValueError(f"No parquet files found for split {split!r} in {DATASET}")
    fs = HfFileSystem()
    rows: list[dict[str, Any]] = []
    for name in files:
        with fs.open(f"datasets/{DATASET}/{name}") as handle:
            file_rows = read_metadata(handle, name)
        print(f"{name}: {len(file_rows)} rows")
        rows.extend(file_rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--out", type=Path, default=Path("data/dev-metadata.csv"))
    args = parser.parse_args()
    total = export_split(args.split, args.out)
    print(f"Wrote {total} rows from {DATASET} split {args.split!r} to {args.out}")


if __name__ == "__main__":
    main()
