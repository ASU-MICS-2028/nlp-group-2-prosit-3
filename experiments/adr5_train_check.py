"""ADR-5 checks, text columns only (no audio downloaded).

1. Speaker leakage: do any speaker_id values of the 20 D1 test clips also appear in the train split?
2. Hours: total duration of 2,000 train clips chosen with seed 42 (all accents), and of the clinical-Setswana subset.

Run: PYTHONPATH=src .venv/bin/python experiments/adr5_train_check.py > evidence/adr5-train-check.txt
"""
import csv
import random
from collections import Counter

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

from manifest.make_manifest import DATASET

COLS = ["audio_id", "speaker_id", "accent", "domain", "duration"]


def read_split(fs, split):
    rows = []
    paths = sorted(fs.glob(f"datasets/{DATASET}/data/{split}-*.parquet"))
    for i, path in enumerate(paths, 1):
        rows += pq.ParquetFile(fs.open(path)).read(columns=COLS).to_pylist()
        print(f"  {split} file {i}/{len(paths)} read", flush=True)
    return rows


fs = HfFileSystem()
test_ids = {r["id"] for r in csv.DictReader(open("evidence/d1-manifest.csv", encoding="utf-8"))}
dev = read_split(fs, "dev")
train = read_split(fs, "train")
print(f"dev {len(dev)} clips, train {len(train)} clips")

test_speakers = {r["speaker_id"] for r in dev if r["audio_id"] in test_ids}
print(f"D1 test clips: {len(test_ids)}; their speakers: {len(test_speakers)}")
overlap = test_speakers & {r["speaker_id"] for r in train}
print(f"test speakers also in train: {len(overlap)}  (ids hidden)")
print(f"test clip ids also in train: {len(test_ids & {r['audio_id'] for r in train})}")

train_sorted = sorted(train, key=lambda r: r["audio_id"])
pick = random.Random(42).sample(train_sorted, 2000)
hours = sum(r["duration"] for r in pick) / 3600
print(f"2,000 random train clips (seed 42, all accents): {hours:.2f} h; "
      f"longest {max(r['duration'] for r in pick):.1f} s; "
      f"clips from test speakers: {sum(r['speaker_id'] in test_speakers for r in pick)}")
print("accents in that pick:", Counter(r["accent"] for r in pick).most_common(6))
print("domains in that pick:", dict(Counter(r["domain"] for r in pick)))

sw = [r for r in train if r["accent"] == "setswana" and r["domain"] == "clinical"]
print(f"train setswana+clinical: {len(sw)} clips, {sum(r['duration'] for r in sw) / 3600:.2f} h, "
      f"{len({r['speaker_id'] for r in sw})} speakers")
sw_all = [r for r in train if r["accent"] == "setswana"]
print(f"train setswana (any domain): {len(sw_all)} clips, {sum(r['duration'] for r in sw_all) / 3600:.2f} h")
