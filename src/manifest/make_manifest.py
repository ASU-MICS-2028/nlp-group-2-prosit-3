"""Build the evaluation subset (PLAN D1, ADR-2) as audio files + a manifest for evaluation.run_eval.

ADR-2: 20 clinical Setswana clips from the `dev` split of evie-8/afrispeech-200, chosen with seed 42,
excluding the pilot clip used in M2.

Steps:
1. Index the split: read ONLY the small text columns of every parquet file (no audio), and remember where each
   clip lives (file, row group, position).
2. Select: keep clips matching accent + domain, drop excluded ids, sort by audio_id (so the order never depends on
   how the files were read), then pick n with random.Random(seed). Same seed -> same clips, on any machine.
3. Export: for each needed row group, read the audio of the chosen rows only, save them as 16 kHz mono WAV in
   <out_dir>/clips/, and write <out_dir>/manifest.csv (id, audio_path, reference, accent, domain, duration).
   Audio goes under data/ which is git-ignored; never commit it.

Run:
  PYTHONPATH=src .venv/bin/python -m manifest.make_manifest --count-only
  PYTHONPATH=src .venv/bin/python -m manifest.make_manifest --out data/d1
"""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

DATASET = "evie-8/afrispeech-200"
TEXT_COLUMNS = ["audio_id", "transcript", "accent", "domain", "duration"]
PILOT_AUDIO_ID = "e80c5101-4c8e-490b-bf7d-04bc453063c0/8cfc67a8f4f2af62f713e3641ee103ff"  # M2, ADR-2
MANIFEST_COLUMNS = ["id", "audio_path", "reference", "accent", "domain", "duration"]


@dataclass(frozen=True)
class ClipRef:
    """Where one clip lives, plus its text columns (no audio)."""

    audio_id: str
    transcript: str
    accent: str
    domain: str
    duration: float
    file: str
    row_group: int
    position: int  # row index inside the row group


def select_clips(refs: list[ClipRef], accent: str, domain: str, exclude: set[str], n: int, seed: int) -> list[ClipRef]:
    """Filter, sort by audio_id, then sample n with a fixed seed. Fails loudly if fewer than n are eligible."""
    eligible = sorted(
        (r for r in refs if r.accent == accent and r.domain == domain and r.audio_id not in exclude),
        key=lambda r: r.audio_id,
    )
    if len(eligible) < n:
        raise ValueError(f"only {len(eligible)} eligible clips for accent={accent!r}, domain={domain!r}; need {n}")
    return random.Random(seed).sample(eligible, n)


def safe_filename(audio_id: str) -> str:
    """audio_id contains '/', which cannot be in a file name."""
    return audio_id.replace("/", "__") + ".wav"


def write_manifest(rows: list[dict[str, str]], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in MANIFEST_COLUMNS})


def index_split(split: str) -> list[ClipRef]:
    """Text columns of every parquet file of a split, with the location of each clip."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    refs: list[ClipRef] = []
    for path in sorted(fs.glob(f"datasets/{DATASET}/data/{split}-*.parquet")):
        pf = pq.ParquetFile(fs.open(path))
        file = path.split(f"datasets/{DATASET}/", 1)[1]
        for group in range(pf.num_row_groups):
            for position, row in enumerate(pf.read_row_group(group, columns=TEXT_COLUMNS).to_pylist()):
                refs.append(ClipRef(row["audio_id"], row["transcript"], row["accent"], row["domain"],
                                    float(row["duration"]), file, group, position))
    return refs


def export_clips(chosen: list[ClipRef], out_dir: str | Path) -> list[dict[str, str]]:
    """Read only the row groups that hold chosen clips; save each as 16 kHz mono WAV. Returns manifest rows."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from huggingface_hub import HfFileSystem

    from models.transcribe import decode_audio

    out_dir = Path(out_dir)
    (out_dir / "clips").mkdir(parents=True, exist_ok=True)
    fs = HfFileSystem()
    by_group: dict[tuple[str, int], list[ClipRef]] = defaultdict(list)
    for ref in chosen:
        by_group[(ref.file, ref.row_group)].append(ref)

    rows: dict[str, dict[str, str]] = {}
    for (file, group), refs in sorted(by_group.items()):
        table = pq.ParquetFile(fs.open(f"datasets/{DATASET}/{file}")).read_row_group(group, columns=["audio_id", "audio"])
        for ref in refs:
            row = table.slice(ref.position, 1).to_pylist()[0]
            if row["audio_id"] != ref.audio_id:
                raise ValueError(f"position mismatch for {ref.audio_id} in {file} row group {group}")
            samples, sample_rate = decode_audio(row["audio"]["bytes"])
            relative = Path("clips") / safe_filename(ref.audio_id)
            sf.write(out_dir / relative, samples, sample_rate)
            rows[ref.audio_id] = {"id": ref.audio_id, "audio_path": str(relative), "reference": ref.transcript,
                                  "accent": ref.accent, "domain": ref.domain, "duration": f"{ref.duration:.2f}"}
        print(f"  {file} row group {group}: saved {len(refs)} clip(s)")
    return [rows[ref.audio_id] for ref in chosen]  # keep the seeded order


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build the D1 evaluation subset and manifest (ADR-2).")
    parser.add_argument("--split", default="dev")
    parser.add_argument("--accent", default="setswana")
    parser.add_argument("--domain", default="clinical")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/d1", help="folder for clips/ and manifest.csv (git-ignored)")
    parser.add_argument("--count-only", action="store_true", help="only count eligible clips; download no audio")
    args = parser.parse_args(argv)

    refs = index_split(args.split)
    eligible = [r for r in refs if r.accent == args.accent and r.domain == args.domain and r.audio_id != PILOT_AUDIO_ID]
    print(f"{args.split}: {len(refs)} clips; {args.accent} + {args.domain} (pilot excluded): {len(eligible)}")
    if args.count_only:
        return
    chosen = select_clips(refs, args.accent, args.domain, {PILOT_AUDIO_ID}, args.n, args.seed)
    print(f"chosen {len(chosen)} with seed {args.seed}; longest {max(r.duration for r in chosen):.1f} s")
    write_manifest(export_clips(chosen, args.out), Path(args.out) / "manifest.csv")
    print(f"wrote {Path(args.out) / 'manifest.csv'}")


if __name__ == "__main__":
    main()
