"""Select a reproducible metadata-only subset from an AfriSpeech metadata CSV (PLAN D1, ADR-2).

Input: the CSV written by `python -m data.export_metadata` (one row per clip, no audio).
Output: a manifest with IDs and labels only (no transcripts), safe to commit to evidence/.

Example:
  PYTHONPATH=src python -m data.select_subset data/dev-metadata.csv evidence/d1-manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path


PILOT_AUDIO_ID = "e80c5101-4c8e-490b-bf7d-04bc453063c0/8cfc67a8f4f2af62f713e3641ee103ff"
ACCENT = "setswana"
DOMAIN = "clinical"
# No transcript column: the transcriber reads the reference text from the dataset itself,
# so the public repo only holds IDs and labels, not dataset content.
OUTPUT_FIELDS = ("audio_id", "source_file", "accent", "domain", "duration")


def is_eligible(row: dict[str, str]) -> bool:
    """ADR-2 filter: clinical Setswana, not the pilot clip, non-empty transcript."""
    return (
        row.get("accent", "").strip().casefold() == ACCENT
        and row.get("domain", "").strip().casefold() == DOMAIN
        and row.get("audio_id", "").strip() != PILOT_AUDIO_ID
        and bool(row.get("transcript", "").strip())
    )


def select_rows(rows: list[dict[str, str]], size: int, seed: int) -> list[dict[str, str]]:
    eligible = [row for row in rows if is_eligible(row)]
    ids = [row["audio_id"] for row in eligible]
    duplicates = sorted({audio_id for audio_id in ids if ids.count(audio_id) > 1})
    if duplicates:
        raise ValueError(f"Duplicate audio_id in eligible rows: {duplicates[:3]}")
    if len(eligible) < size:
        raise ValueError(f"Requested {size} clips, but found only {len(eligible)} eligible rows")
    # Sort first so the same seed picks the same clips even if the CSV rows arrive in another order.
    eligible.sort(key=lambda row: row["audio_id"])
    return random.Random(seed).sample(eligible, size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input_csv", type=Path, help="Metadata CSV from data.export_metadata")
    parser.add_argument("output_csv", type=Path, help="Where to write the selected manifest")
    parser.add_argument("--size", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.size < 1:
        parser.error("--size must be at least 1")

    with args.input_csv.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    eligible_count = sum(is_eligible(row) for row in rows)
    selected = select_rows(rows, args.size, args.seed)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=OUTPUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(selected)
    print(f"Read {len(rows)} rows; {eligible_count} eligible ({ACCENT}, {DOMAIN}, not pilot, non-empty transcript)")
    print(f"Wrote {len(selected)} rows (seed {args.seed}) to {args.output_csv}")


if __name__ == "__main__":
    main()
