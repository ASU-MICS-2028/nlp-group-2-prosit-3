# 6. Evaluation and results (Q2, Q4)

Owner: Opei. Budget: about 2 pages. Status: integrated text is in report/full-draft.md §B.6-B.7 (PR #23). This file keeps the owner's checked numbers and the C1 status.
Every number here must have a row in experiments/log.md or a file in evidence/.
Tables 6.1 and 6.2 and the examples in 6.3 come from `python -m evaluation.report --run LABEL=run.csv ...` (one --run per model).

## 6.1 Main results
- whisper-small, zero-shot, 20 D1 clips (clinical, Setswana, 4 speakers, seed 42): **WER 0.3065 (99/323; S 46, D 1, I 52)**.
  Log row s1-whisper-d1; evidence/s1-whisper-small-d1.summary.txt. Re-checked 5 Dec with `evaluation.report`: same numbers.
- RNN/CTC row: TBD (PR #20, ADR-5).

## 6.2 Per accent and clinical vs general (C1, if reached)
- Not possible on D1: every clip is Setswana and clinical, so the breakdown has one row per group (0.3065).
  Write this as a limit, not a result: "our test set has one accent label and one domain, so we cannot say how
  WER changes across accents or between clinical and general speech."
- If a wider test set is agreed (plan in learnings/evaluation.md), fill this from `evaluation.report` section 2-3.

## 6.3 Error examples
- 52 of the 99 errors are insertions, mostly spoken punctuation ("full stop", "comma"): dropping only those two gives
  0.2755 (evidence/s1-whisper-small-d1.sensitivity.txt, diagnostic, not the headline).
- Worst clip holds 24 of 99 errors; without it WER is 0.2500 (evidence/s1-whisper-small-d1.per-clip.txt, PR #23).
- Clinical meaning errors: "suppository" -> "supervisory", "loop diuretic" (unconfirmed by ear, evidence/s1-ear-check.txt) -> "lube diuretic" (evidence/s1-whisper-small-d1.csv).

## 6.4 Negative results
- TBD (report them; e.g. if the small RNN scores badly)
