"""Transcribe a list of clips with one model, save the transcripts, and score them with our WER code.

This is the glue for M2 (first real WER), S1 (RNN vs transformer on the SAME clips) and C1 (per accent/domain):
every model goes through the same input checks, the same CSV and the same `evaluation.wer` code.

Input: a manifest CSV (D1 makes it) with columns
  id, audio_path, reference           and optionally accent, domain (kept and usable with --by)
Output (both written next to each other):
  <out>.csv          id, reference, hypothesis, accent, domain, status   (status "ok" or the error message)
  <out>.summary.txt  model, clips, how many failed, seconds taken, WER table (copy into evidence/)

Run:
  python -m evaluation.run_eval manifest.csv --model openai/whisper-small --out evidence/m2-whisper-small --by accent

Clips that fail the input checks are NOT dropped silently: they are listed with their error and scored as an
empty transcript (all words deleted), so a model cannot look better by failing on hard clips.
"""

from __future__ import annotations

import argparse
import csv
import platform
import time
from pathlib import Path

from demo.audio_checks import AudioError, load_and_check
from demo.pipeline import Transcriber, run_model
from demo.whisper_model import make_transcriber
from evaluation.wer import evaluate_rows, format_table, words

MANIFEST_COLUMNS = ("id", "audio_path", "reference")
EXTRA_COLUMNS = ("accent", "domain")


def load_manifest(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = [c for c in MANIFEST_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing column(s) {missing}; need {list(MANIFEST_COLUMNS)}")
        rows = [dict(r) for r in reader]
    if not rows:
        raise ValueError(f"{path}: the manifest has no clips")
    base = Path(path).parent
    for row in rows:
        if not words(row["reference"] or ""):
            raise ValueError(f"{path}: clip {row['id']!r} has an empty reference, WER is undefined")
        audio = Path(row["audio_path"])
        row["audio_path"] = str(audio if audio.is_absolute() else base / audio)  # relative to the manifest
    return rows


def transcribe_rows(rows: list[dict[str, str]], model: Transcriber) -> list[dict[str, str]]:
    results = []
    for row in rows:
        out = {"id": row["id"], "reference": row["reference"], "hypothesis": "", "status": "ok"}
        for col in EXTRA_COLUMNS:
            out[col] = row.get(col, "")
        try:
            audio = load_and_check(row["audio_path"])
            out["hypothesis"] = (run_model(model, audio.samples, audio.sample_rate) or "").strip()
        except AudioError as err:
            out["status"] = str(err)
        results.append(out)
    return results


def write_outputs(results: list[dict[str, str]], out: str | Path, header: str, by: str | None) -> str:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ["id", "reference", "hypothesis", *EXTRA_COLUMNS, "status"]
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    failed = [r for r in results if r["status"] != "ok"]
    lines = [header, f"clips: {len(results)}   failed input/model checks: {len(failed)}"]
    lines += [f"  FAILED {r['id']}: {r['status']}" for r in failed]
    lines += ["", format_table(evaluate_rows(results, by=by))]
    summary = "\n".join(lines) + "\n"
    out.with_suffix(".summary.txt").write_text(summary, encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Transcribe a manifest of clips and score WER.")
    parser.add_argument("manifest", help="CSV with id, audio_path, reference (+ accent, domain)")
    parser.add_argument("--model", default="stub", help='"stub" or a Hugging Face id, e.g. openai/whisper-small')
    parser.add_argument("--out", required=True, help="output path without extension, e.g. evidence/m2-run1")
    parser.add_argument("--by", help="group WER by this column, e.g. accent or domain")
    args = parser.parse_args(argv)

    rows = load_manifest(args.manifest)
    model = make_transcriber(args.model)
    start = time.perf_counter()
    results = transcribe_rows(rows, model)
    seconds = time.perf_counter() - start
    header = (
        f"model: {args.model}   manifest: {args.manifest}   seconds: {seconds:.1f}\n"
        f"python {platform.python_version()} on {platform.platform()} ({platform.processor() or 'cpu unknown'})"
    )
    print(write_outputs(results, args.out, header, args.by))


if __name__ == "__main__":
    main()
