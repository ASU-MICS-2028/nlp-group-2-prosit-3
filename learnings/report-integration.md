# Learnings: report integration

Owner: Nana   Backup: Elise (also checks Nana's own sections)

## What was done
- **R1 skeleton:** one file per report section in `report/sections/`, numbered like `report/outline.md`
  (01 intro, 02 Q1, 03 Q2, 04 Q3, 05 approach, 06 results, 07 limits, 08 conclusion). Each has owner, page budget,
  headings and "TBD" slots. No content was written for the owners: each owner writes their own words.
- **First integrator check:** Q1 (`02-q1-rnns.md`). 9 issues in `report/integrator-checks.md`, 4 must be fixed
  before the final PDF (sources read from abstracts only, a claim about S1 that does not exist yet, two uncited claims).
- **Second integrator check (2026-12-04):** the M2, D1 and S1 whisper-small evidence. All three WERs reproduced
  exactly from the committed CSVs (0.6000, 0.6000, 0.3065). 11 issues, mostly about wording: the test set is small and
  narrow, one clip gives 24 of 99 errors, and the spoken-punctuation diagnostic misses some words ("coma", "hyphen").
- Not done: the ACL LaTeX/PDF. The team decides Overleaf or repo first.

## How to check it
- Recompute the S1 WER: `PYTHONPATH=src python -m evaluation.wer evidence/s1-whisper-small-d1.csv` (expect 0.3065).
- Open `report/sections/` and compare the file list with the table in `report/outline.md`.
- Recompute the Q1 worked example: `python3 -c "import math; h=0
for x in (1,0,0): h=math.tanh(0.5*x+0.8*h); print(round(h,4))"` gives 0.4621, 0.3537, 0.2757.

## Glossary (every technical term in one line)
- Integrator: the person who checks that every claim in the report traces to a read source or an evidence file.
- Evidence file: a saved output in `evidence/` (or a row in `experiments/log.md`) that a report number comes from.
- TBD slot: a marked gap where a result will go once it exists; never filled with a guess.
- Skeleton: section headings and notes with no prose yet.
- Honesty issue: a sentence that claims more than we have (e.g. present tense for work not done).

## Viva practice (5 questions with answers)

1. Q: What does the integrator do, and why does our report need one?
   A: The integrator reads every sentence of the report and asks two things: which source or evidence file backs this
   claim, and has someone in the team actually read or produced it? Numbers are recomputed. Issues go to the section
   owner, who fixes them and ticks the row in `report/integrator-checks.md`. We need it because our rules (AGENTS.md)
   say every report number must have a file in `evidence/` or a row in `experiments/log.md`, and every source must be
   one we read. The report is 45% of the grade, and a claim we cannot back is also a viva risk.
   AI draft, checked by: nobody yet

2. Q: Q1 line 70 says our LSTM + CTC model (S1) "follows exactly the pipeline above". Why did you flag that?
   A: S1 does not exist yet (PLAN.md: S1 is `todo`). The present tense claims work that is not done. Even if S1 is
   built by submission, its real design might differ (other features, other layers), and then the sentence would be
   wrong. So we either write "will follow" or update the sentence after S1 exists and can be pointed to in the repo.
   AI draft, checked by: nobody yet

3. Q: Why do the section skeletons have "TBD" slots instead of the WER numbers we expect?
   A: Because a number in the report must come from a run we did (a row in `experiments/log.md`) or a cited source.
   Writing an expected number would be an invented result. The only real-model run so far (m3-colab-1, WER 0.2564)
   is one self-recorded clip, not AfriSpeech, so it cannot be a headline result either. TBD makes the gap visible so
   it gets filled with evidence later.
   AI draft, checked by: nobody yet

4. Q: Walk through the RNN worked example in Q1. What does it show?
   A: With W_x = 0.5, W_h = 0.8, b = 0, h0 = 0 and inputs (1, 0, 0):
   h1 = tanh(0.5 x 1 + 0.8 x 0) = 0.462; h2 = tanh(0.8 x 0.462) = 0.354; h3 = tanh(0.8 x 0.354) = 0.276.
   (Recomputed in Python for the check: 0.4621, 0.3537, 0.2757.) The hidden state still carries the "sound" from
   step 1, but it shrinks each step. That fading memory is why plain RNNs struggle with long sequences, and the same
   repeated multiplying shrinks the training signal (0.8^50 is about 0.00001).
   AI draft, checked by: nobody yet

5. Q: The Q1 check found no factual error. Why is the verdict still "not ready"?
   A: "No factual error" only means nothing contradicts the abstracts we had. The author (and the checker) read only
   abstracts, not the full papers, so claims beyond the abstracts are unconfirmed. Two claims have no citation
   (lines 73-76), one claims work not done (line 70), and the owner's checklist is unticked. Those 4 issues are marked
   as must-fix before the final PDF. Also, Elise checks Nana's own sections, because nobody should be the only
   checker of their own work.
   AI draft, checked by: nobody yet

## Sources used
- AGENTS.md (repo rules for evidence and citations), report/outline.md, knowledge/reading-list.md.
