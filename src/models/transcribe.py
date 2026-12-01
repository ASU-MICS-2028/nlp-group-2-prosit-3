"""Transcribe AfriSpeech clips with a pretrained model and write a CSV for the WER tool (PLAN M2).

Steps:
1. Find the clip by `audio_id` inside one parquet file of evie-8/afrispeech-200, reading only
   the small `audio_id` column first, then the audio of the ONE row group that holds the clip
   (so we never download a whole 500 MB file's worth of audio we do not need).
2. Decode the audio, mix to mono, resample to 16 kHz (what Whisper expects).
3. Run the model zero-shot (ADR-1: openai/whisper-small; whisper-base/tiny as fallback) through the shared
   adapter in src/demo/whisper_model.py, the same one the demo and evaluation.run_eval use.
4. Write `id, reference, hypothesis, accent, domain` so `python -m evaluation.wer` can score it.

Example (pilot clip from ADR-2):
  PYTHONPATH=src .venv/bin/python -m models.transcribe \
      --file data/dev-00000-of-00006.parquet \
      --audio-id e80c5101-4c8e-490b-bf7d-04bc453063c0/8cfc67a8f4f2af62f713e3641ee103ff \
      --out evidence/m2-pilot-whisper-small.csv
"""

from __future__ import annotations

import argparse
import csv
import io
import platform
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATASET = "evie-8/afrispeech-200"
TARGET_SAMPLE_RATE = 16_000
TEXT_COLUMNS = ["audio_id", "transcript", "accent", "domain", "duration"]
CSV_COLUMNS = ["id", "reference", "hypothesis", "accent", "domain"]


@dataclass
class Clip:
    audio_id: str
    reference: str
    accent: str
    domain: str
    samples: np.ndarray  # mono float32 at TARGET_SAMPLE_RATE
    sample_rate: int


def find_index(audio_ids: list[str], audio_id: str) -> int:
    """Position of `audio_id` in a list; fails loudly if missing or duplicated."""
    hits = [i for i, value in enumerate(audio_ids) if value == audio_id]
    if not hits:
        raise ValueError(f"audio_id {audio_id!r} not found")
    if len(hits) > 1:
        raise ValueError(f"audio_id {audio_id!r} appears {len(hits)} times")
    return hits[0]


def decode_audio(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Bytes of an audio file -> mono float32 samples at TARGET_SAMPLE_RATE."""
    import librosa
    import soundfile as sf

    if not audio_bytes:
        raise ValueError("clip has no audio bytes")
    samples, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    mono = samples.mean(axis=1)
    if sample_rate != TARGET_SAMPLE_RATE:
        mono = librosa.resample(mono, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE)
    return mono.astype(np.float32), TARGET_SAMPLE_RATE


def load_clip(parquet_file: str, audio_id: str) -> Clip:
    """Read one clip from the Hub, downloading only the row group that contains it."""
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    path = f"datasets/{DATASET}/{parquet_file}"
    pf = pq.ParquetFile(HfFileSystem().open(path))
    for group in range(pf.num_row_groups):
        ids = pf.read_row_group(group, columns=["audio_id"]).column("audio_id").to_pylist()
        if audio_id not in ids:
            continue
        row = pf.read_row_group(group, columns=TEXT_COLUMNS + ["audio"]).slice(find_index(ids, audio_id), 1).to_pylist()[0]
        samples, sample_rate = decode_audio(row["audio"]["bytes"])
        return Clip(audio_id, row["transcript"], row["accent"], row["domain"], samples, sample_rate)
    raise ValueError(f"audio_id {audio_id!r} not found in {parquet_file}")


def transcribe(samples: np.ndarray, sample_rate: int, model_name: str) -> str:
    """Zero-shot transcription through the team's shared adapter (src/demo/whisper_model.py),
    so the demo, M2 and S1 all use the same model settings (English, transcribe, 30 s chunks)."""
    from demo.whisper_model import make_transcriber

    return make_transcriber(model_name)(samples, sample_rate)


def write_csv(rows: list[dict[str, str]], out_path: str | Path) -> None:
    """Write rows with exactly CSV_COLUMNS, the format evaluation.wer reads."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row[column] for column in CSV_COLUMNS})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Transcribe one AfriSpeech clip and write a WER-ready CSV.")
    parser.add_argument("--file", required=True, help="parquet file inside the dataset, e.g. data/dev-00000-of-00006.parquet")
    parser.add_argument("--audio-id", required=True)
    parser.add_argument("--model", default="openai/whisper-small")
    parser.add_argument("--out", required=True, help="CSV to write (id, reference, hypothesis, accent, domain)")
    args = parser.parse_args(argv)

    start = time.perf_counter()
    clip = load_clip(args.file, args.audio_id)
    loaded = time.perf_counter()
    hypothesis = transcribe(clip.samples, clip.sample_rate, args.model)
    done = time.perf_counter()

    write_csv([{"id": clip.audio_id, "reference": clip.reference, "hypothesis": hypothesis,
                "accent": clip.accent, "domain": clip.domain}], args.out)
    print(f"model: {args.model}")
    print(f"clip: {clip.audio_id} ({len(clip.samples) / clip.sample_rate:.1f} s, {clip.accent}, {clip.domain})")
    print(f"reference:  {clip.reference}")
    print(f"hypothesis: {hypothesis}")
    print(f"load {loaded - start:.1f} s, transcribe {done - loaded:.1f} s (includes model load)")
    print(f"hardware: {platform.platform()} {platform.processor()}, CPU")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
