"""WER report for one or more models on the same clips (PLAN S1 comparison and C1 breakdown).

Input: one transcripts CSV per model, as written by `evaluation.run_eval` or `models.transcribe`
(columns id, reference, hypothesis, accent, domain; optional status). Give each a short label:

  python -m evaluation.report \
      --run whisper-small=evidence/s1-whisper-small.csv \
      --run rnn-ctc=evidence/s1-rnn-ctc.csv \
      --out evidence/s1-c1-report.md

The report (Markdown, ready to paste into report section 6) has:
  1. Main table: one row per model, corpus WER with S, D, I, N.
  2. WER by accent and 3. by domain (clinical vs general): one column per model.
  4. Clip by clip: for two models, on how many clips each one did better.
  5. Hardest clips per model: reference vs hypothesis, for the error-examples section.

Fairness rules (understanding.md, "same data, split, metric"): every run must contain exactly the same clip ids,
otherwise the report stops. Groups with fewer than MIN_CLIPS clips are marked, because a WER from 2 clips says little.
All WERs come from evaluation.wer (ADR-3 normalisation, numbers NOT converted).
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

from evaluation.wer import ErrorCounts, count_errors, load_rows

MIN_CLIPS = 5  # our choice: below this a group's WER is shown but flagged as too few clips
GROUP_COLUMNS = ("accent", "domain")


def parse_run(spec: str) -> tuple[str, Path]:
    label, sep, path = spec.partition("=")
    if not sep or not label.strip() or not path.strip():
        raise ValueError(f"--run must look like LABEL=path.csv, got {spec!r}")
    return label.strip(), Path(path.strip())


def load_runs(specs: list[str]) -> dict[str, list[dict[str, str]]]:
    runs: dict[str, list[dict[str, str]]] = {}
    for spec in specs:
        label, path = parse_run(spec)
        if label in runs:
            raise ValueError(f"label {label!r} is used twice")
        runs[label] = load_rows(path)
    if not runs:
        raise ValueError("give at least one --run")
    check_same_clips(runs)
    return runs


def check_same_clips(runs: dict[str, list[dict[str, str]]]) -> None:
    """A fair comparison needs the same clips with the same references in every run."""
    first_label, first_rows = next(iter(runs.items()))
    ids = [r["id"] for r in first_rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"run {first_label!r} has duplicate clip ids")
    refs = {r["id"]: r["reference"] for r in first_rows}
    for label, rows in runs.items():
        other = {r["id"]: r["reference"] for r in rows}
        if len(other) != len(rows):
            raise ValueError(f"run {label!r} has duplicate clip ids")
        if set(other) != set(refs):
            only_first = sorted(set(refs) - set(other))[:3]
            only_this = sorted(set(other) - set(refs))[:3]
            raise ValueError(
                f"runs {first_label!r} and {label!r} do not cover the same clips "
                f"(e.g. only in {first_label}: {only_first}; only in {label}: {only_this})"
            )
        changed = [i for i in refs if refs[i] != other[i]]
        if changed:
            raise ValueError(f"run {label!r} has a different reference text for clip(s) {changed[:3]}")


def clip_counts(rows: list[dict[str, str]]) -> dict[str, ErrorCounts]:
    return {r["id"]: count_errors(r["reference"], r["hypothesis"]) for r in rows}


def total(counts: list[ErrorCounts]) -> ErrorCounts:
    out = ErrorCounts()
    for c in counts:
        out = out + c
    return out


def failed_clips(rows: list[dict[str, str]]) -> int:
    return sum(1 for r in rows if (r.get("status") or "ok") != "ok")


def main_table(runs: dict[str, list[dict[str, str]]]) -> list[str]:
    lines = ["| model | clips | failed | N (words) | S | D | I | WER |", "|---|---|---|---|---|---|---|---|"]
    for label, rows in runs.items():
        t = total(list(clip_counts(rows).values()))
        lines.append(
            f"| {label} | {len(rows)} | {failed_clips(rows)} | {t.ref_words} | {t.substitutions} | "
            f"{t.deletions} | {t.insertions} | {t.wer:.4f} |"
        )
    return lines


def group_table(runs: dict[str, list[dict[str, str]]], column: str) -> list[str]:
    labels = list(runs)
    first_rows = next(iter(runs.values()))
    group_of = {r["id"]: (r.get(column) or "unknown").strip() or "unknown" for r in first_rows}
    groups = sorted(set(group_of.values()))
    lines = [
        f"| {column} | clips | N (words) | " + " | ".join(f"WER {lab}" for lab in labels) + " | note |",
        "|---|---|---|" + "---|" * len(labels) + "---|",
    ]
    per_run = {lab: clip_counts(rows) for lab, rows in runs.items()}
    for g in groups:
        ids = [i for i, v in group_of.items() if v == g]
        wers = [total([per_run[lab][i] for i in ids]) for lab in labels]
        note = f"fewer than {MIN_CLIPS} clips: do not compare" if len(ids) < MIN_CLIPS else ""
        lines.append(
            f"| {g} | {len(ids)} | {wers[0].ref_words} | " + " | ".join(f"{w.wer:.4f}" for w in wers) + f" | {note} |"
        )
    return lines


def head_to_head(runs: dict[str, list[dict[str, str]]]) -> list[str]:
    if len(runs) != 2:
        return ["(only shown when exactly two models are compared)"]
    (a, rows_a), (b, rows_b) = runs.items()
    ca, cb = clip_counts(rows_a), clip_counts(rows_b)
    a_better = sum(1 for i in ca if ca[i].wer < cb[i].wer)
    b_better = sum(1 for i in ca if cb[i].wer < ca[i].wer)
    ties = len(ca) - a_better - b_better
    return [
        f"- {a} has the lower clip WER on {a_better} of {len(ca)} clips.",
        f"- {b} has the lower clip WER on {b_better} of {len(ca)} clips.",
        f"- Same WER on {ties} clips.",
    ]


def hardest_clips(runs: dict[str, list[dict[str, str]]], k: int) -> list[str]:
    lines: list[str] = []
    for label, rows in runs.items():
        counts = clip_counts(rows)
        worst = sorted(rows, key=lambda r: (-counts[r["id"]].wer, r["id"]))[:k]
        lines += [f"**{label}**", "", "| id | accent | domain | WER | reference | hypothesis |", "|---|---|---|---|---|---|"]
        for r in worst:
            cell = lambda s: (s or "").replace("|", "/")  # noqa: E731 - keep table cells intact
            lines.append(
                f"| {r['id']} | {r.get('accent', '')} | {r.get('domain', '')} | {counts[r['id']].wer:.2f} | "
                f"{cell(r['reference'])} | {cell(r['hypothesis'])} |"
            )
        lines.append("")
    return lines


def build_report(runs: dict[str, list[dict[str, str]]], sources: list[str], k: int = 5) -> str:
    n_clips = len(next(iter(runs.values())))
    parts = [
        "# WER report (S1 comparison, C1 breakdown)",
        "",
        f"Runs: {', '.join(sources)}. Same {n_clips} clips in every run (checked).",
        "WER from src/evaluation/wer.py with ADR-3 normalisation (numbers are NOT converted: '42' vs 'forty two' counts).",
        "Corpus WER = all errors / all reference words in that group. Failed clips count as empty transcripts.",
        "",
        "## 1. Main results",
        "",
        *main_table(runs),
        "",
    ]
    for n, column in enumerate(GROUP_COLUMNS, start=2):
        parts += [f"## {n}. WER by {column}", "", *group_table(runs, column), ""]
    parts += ["## 4. Clip by clip", "", *head_to_head(runs), "", f"## 5. Hardest clips (top {k} per model)", ""]
    parts += hardest_clips(runs, k)
    return "\n".join(parts).rstrip() + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare models and break WER down by accent and domain.")
    parser.add_argument("--run", action="append", default=[], help="LABEL=path.csv, once per model")
    parser.add_argument("--out", help="write the Markdown report here (also printed)")
    parser.add_argument("--top", type=int, default=5, help="hardest clips to list per model")
    args = parser.parse_args(argv)
    try:
        runs = load_runs(args.run)
    except ValueError as err:  # a plain message, not a traceback
        parser.error(str(err))
    report = build_report(runs, args.run, k=args.top)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    main()
