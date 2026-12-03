"""Diagnostic only (NOT a headline number): how much of a run's WER comes from things that are not hearing errors.

A: drop spoken punctuation ("full stop", "comma") that the model wrote as words from the hypothesis.
B: A, plus un-glue reference words joined by text-extraction artefacts in the AfriSpeech transcripts
   (list found by reading the 20 D1 references; see evidence/d1-manifest-build.txt).

The headline WER stays the ADR-3 score; these numbers only inform the ADR-3 decision.

Run: PYTHONPATH=src .venv/bin/python experiments/s1_sensitivity.py evidence/s1-whisper-small-d1.csv
"""

from __future__ import annotations

import csv
import re
import sys

from evaluation.wer import corpus_wer

SPOKEN_PUNCTUATION = re.compile(r"\b(full stops?|comma)\b", re.IGNORECASE)
GLUED = {
    "ifneeded": "if needed", "ondisposable": "on disposable", "ascarotid": "as carotid",
    "thyroid,parathyroids": "thyroid, parathyroids", "andinfiltrates": "and infiltrates",
    "antagonistshave": "antagonists have", "probeswith": "probes with", "massoccurring": "mass occurring",
    "tuberculosiselsewhere": "tuberculosis elsewhere", "andrefractory": "and refractory", "cervixand": "cervix and",
    "oncut": "on cut", "loopdiuretic": "loop diuretic", "thiazide2": "thiazide",
}


def drop_spoken_punctuation(text: str) -> str:
    return SPOKEN_PUNCTUATION.sub(" ", text)


def unglue(text: str) -> str:
    for glued, fixed in GLUED.items():
        text = re.sub(re.escape(glued), fixed, text, flags=re.IGNORECASE)
    return text


def main(csv_path: str) -> None:
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    pairs = [(r["reference"], r["hypothesis"]) for r in rows]
    spoken = sum(len(SPOKEN_PUNCTUATION.findall(h)) for _, h in pairs)
    base = corpus_wer(pairs)
    a = corpus_wer([(ref, drop_spoken_punctuation(hyp)) for ref, hyp in pairs])
    b = corpus_wer([(unglue(ref), drop_spoken_punctuation(hyp)) for ref, hyp in pairs])
    print(f"file: {csv_path}  clips: {len(rows)}  spoken punctuation words in hypotheses: {spoken}")
    print(f"headline (ADR-3, as scored):                 WER {base.wer:.4f} ({base.errors}/{base.ref_words})")
    print(f"diagnostic A (drop spoken full stop/comma):  WER {a.wer:.4f} ({a.errors}/{a.ref_words})")
    print(f"diagnostic B (A + un-glue {len(GLUED)} reference artefacts): WER {b.wer:.4f} ({b.errors}/{b.ref_words})")


if __name__ == "__main__":
    main(sys.argv[1])
