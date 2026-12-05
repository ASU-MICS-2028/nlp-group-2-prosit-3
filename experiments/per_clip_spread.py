"""Per-clip error spread for one results CSV (diagnostic for the report, integrator-check issue 2).

Shows how much one clip moves the corpus WER on a small test set: errors per clip, per-clip WER,
and the corpus WER with the worst clip left out. Uses our own WER code (ADR-3), no new scoring.

Usage: PYTHONPATH=src python experiments/per_clip_spread.py evidence/s1-whisper-small-d1.csv
"""

import csv
import statistics
import sys

from evaluation.wer import count_errors


def main(path: str) -> None:
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("status", "ok") == "ok"]

    clips = []
    for r in rows:
        c = count_errors(r["reference"], r["hypothesis"])
        clips.append((c.errors, c.ref_words))

    total_err = sum(e for e, _ in clips)
    total_n = sum(n for _, n in clips)
    per_clip_wer = sorted((e / n for e, n in clips if n), reverse=True)
    worst_err, worst_n = max(clips)

    print(f"file: {path}  clips: {len(clips)}")
    print(f"corpus WER: {total_err}/{total_n} = {total_err / total_n:.4f}")
    print("errors per clip (high to low):", sorted((e for e, _ in clips), reverse=True))
    print(f"worst clip: {worst_err} errors on {worst_n} reference words "
          f"({worst_err / total_err:.0%} of all errors)")
    rest_err, rest_n = total_err - worst_err, total_n - worst_n
    print(f"corpus WER without the worst clip: {rest_err}/{rest_n} = {rest_err / rest_n:.4f}")
    print(f"per-clip WER: median {statistics.median(per_clip_wer):.4f}, "
          f"min {min(per_clip_wer):.4f}, max {max(per_clip_wer):.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
