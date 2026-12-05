"""Find recordings that appear in BOTH the dev and train splits of evie-8/afrispeech-200 (ADR-5, C1).

Why: experiments/adr5_train_check.py found 1 D1 test clip id inside train. This script asks how many dev clips
are in train in total, whether they are really the same recording, and how their labels differ. Any dev clip that
is also in train must not be used to score a model trained on train (S1 RNN, C1 wider test set).

Same recording = same audio_id AND same path, transcript and duration. For dev clips in the D1 test set it also
compares the audio bytes (SHA-256), reading only the row groups that hold them.

Reads text columns only (no audio, except the few D1 clips above). Text columns are cached in the git-ignored
data/ folder so a re-run does not download them again.

Run:
  PYTHONPATH=src .venv/bin/python -m manifest.dev_train_duplicates \
      --out-csv evidence/dev-train-duplicates.csv --out-txt evidence/dev-train-duplicates.txt
Output CSV holds ids and labels only (no transcripts).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

from manifest.make_manifest import DATASET

COLUMNS = ["audio_id", "speaker_id", "accent", "domain", "duration", "path", "transcript"]
CACHE_FIELDS = COLUMNS + ["source_file"]
OUT_FIELDS = ["audio_id", "in_d1_test", "dev_accent", "train_accent", "domain", "dev_source_file", "train_source_file"]
BLOCK_SIZE = 64 * 1024  # small read blocks: the default read-ahead drags in audio bytes (see PR #18 comment)


# ---------- pure logic (tested) ----------

def same_recording(dev_row: dict[str, Any], train_row: dict[str, Any]) -> bool:
    return (
        dev_row["path"] == train_row["path"]
        and str(dev_row["transcript"]).strip() == str(train_row["transcript"]).strip()
        and abs(float(dev_row["duration"]) - float(train_row["duration"])) < 0.01
    )


def find_duplicates(dev: list[dict[str, Any]], train: list[dict[str, Any]], test_ids: set[str]) -> list[dict[str, Any]]:
    """One record per dev clip whose audio_id is also in train."""
    by_id: dict[str, dict[str, Any]] = {}
    for row in train:
        if row["audio_id"] in by_id:
            raise ValueError(f"audio_id appears twice in train: {row['audio_id']!r}")
        by_id[row["audio_id"]] = row
    found = []
    for d in dev:
        t = by_id.get(d["audio_id"])
        if t is None:
            continue
        found.append({
            "audio_id": d["audio_id"],
            "in_d1_test": d["audio_id"] in test_ids,
            "same_recording": same_recording(d, t),
            "same_speaker": d["speaker_id"] == t["speaker_id"],
            "dev_accent": d["accent"],
            "train_accent": t["accent"],
            "domain": d["domain"] if d["domain"] == t["domain"] else f"{d['domain']} / {t['domain']}",
            "dev_source_file": d.get("source_file", ""),
            "train_source_file": t.get("source_file", ""),
        })
    return found


def summary(dupes: list[dict[str, Any]], dev_count: int, train_count: int) -> list[str]:
    in_test = [x["audio_id"] for x in dupes if x["in_d1_test"]]
    pairs = Counter((x["dev_accent"], x["train_accent"]) for x in dupes if x["dev_accent"] != x["train_accent"])
    return [
        f"dev clips: {dev_count}; train clips: {train_count}",
        f"dev audio_ids also in train: {len(dupes)}",
        f"  same recording (path + transcript + duration): {sum(x['same_recording'] for x in dupes)}",
        f"  same speaker_id: {sum(x['same_speaker'] for x in dupes)}",
        f"  accent label differs: {sum(x['dev_accent'] != x['train_accent'] for x in dupes)}",
        f"  domain label differs: {sum('/' in x['domain'] for x in dupes)}",
        f"  in the D1 test set (evidence/d1-manifest.csv): {len(in_test)} {[i[:8] + '...' for i in in_test]}",
        "most common accent relabels (dev -> train): "
        + ", ".join(f"{a} -> {b}: {n}" for (a, b), n in pairs.most_common(5)),
    ]


# ---------- I/O (network; not unit-tested) ----------

def load_split(split: str, cache_dir: Path) -> list[dict[str, Any]]:
    cache = cache_dir / f"{split}-metadata-full.csv"
    if cache.exists():
        with cache.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if rows and set(CACHE_FIELDS) <= set(rows[0]):
            print(f"{split}: {len(rows)} rows from cache {cache}", flush=True)
            return rows
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    prefix = f"datasets/{DATASET}/"
    files = sorted(fs.glob(f"{prefix}data/{split}-*.parquet"))
    if not files:
        raise ValueError(f"No parquet files for split {split!r}")
    rows = []
    for number, path in enumerate(files, start=1):
        parquet = pq.ParquetFile(fs.open(path, block_size=BLOCK_SIZE))
        missing = [c for c in COLUMNS if c not in parquet.schema_arrow.names]  # pyarrow skips unknown names silently
        if missing:
            raise ValueError(f"{path} is missing columns {missing}")
        for row in parquet.read(columns=COLUMNS).to_pylist():
            row["source_file"] = path.removeprefix(prefix)
            rows.append(row)
        print(f"  {split} {number}/{len(files)} read", flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with cache.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CACHE_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def audio_sha256(source_file: str, audio_id: str) -> str:
    """SHA-256 of one clip's audio bytes, reading only the row group that holds it."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    parquet = pq.ParquetFile(HfFileSystem().open(f"datasets/{DATASET}/{source_file}", block_size=BLOCK_SIZE))
    for group in range(parquet.num_row_groups):
        ids = parquet.read_row_group(group, columns=["audio_id"]).column("audio_id").to_pylist()
        if audio_id in ids:
            audio = parquet.read_row_group(group, columns=["audio"]).column("audio").to_pylist()[ids.index(audio_id)]
            return hashlib.sha256(audio["bytes"]).hexdigest()
    raise ValueError(f"{audio_id!r} not found in {source_file}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, default=Path("evidence/d1-manifest.csv"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data"))
    parser.add_argument("--out-csv", type=Path, required=True)
    parser.add_argument("--out-txt", type=Path, required=True)
    parser.add_argument("--skip-audio", action="store_true", help="Do not download audio to compare bytes")
    args = parser.parse_args()

    with args.manifest.open(newline="", encoding="utf-8") as handle:
        test_ids = {row["id"] for row in csv.DictReader(handle)}
    dev, train = load_split("dev", args.cache_dir), load_split("train", args.cache_dir)
    dupes = find_duplicates(dev, train, test_ids)
    # Write the results BEFORE any network step, so a timeout cannot lose the analysis.
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUT_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(dupes)
    lines = [f"Dataset: {DATASET}. Script: src/manifest/dev_train_duplicates.py", ""]
    lines += summary(dupes, len(dev), len(train))
    lines += ["", "Audio bytes check for duplicates in the D1 test set (SHA-256, first 16 hex):"]
    args.out_txt.write_text("\n".join(lines + ["  not run yet"]) + "\n", encoding="utf-8")

    to_check = [x for x in dupes if x["in_d1_test"]]
    if to_check and not args.skip_audio:
        print(f"Checking audio bytes for {len(to_check)} D1 test clip(s); this downloads one row group per split...", flush=True)
    for x in to_check:
        if args.skip_audio:
            lines.append(f"  {x['audio_id'][:8]}...: not checked (--skip-audio)")
            continue
        try:
            dev_hash = audio_sha256(x["dev_source_file"], x["audio_id"])
            train_hash = audio_sha256(x["train_source_file"], x["audio_id"])
        except Exception as error:  # network failures must not hide the results above
            lines.append(f"  {x['audio_id'][:8]}...: NOT CHECKED ({type(error).__name__}: {error})")
            continue
        verdict = "identical" if dev_hash == train_hash else "DIFFERENT"
        lines.append(f"  {x['audio_id'][:8]}...: dev {dev_hash[:16]}  train {train_hash[:16]}  -> {verdict}")
    text = "\n".join(lines) + "\n"
    print(text, end="")
    args.out_txt.write_text(text, encoding="utf-8")
    print(f"Wrote {args.out_txt} and {args.out_csv} ({len(dupes)} rows)")


if __name__ == "__main__":
    main()
