# Learnings: report integration

Owner: Nana   Backup: Elise (also checks Nana's own sections)

## What was done
- **R1 skeleton:** one file per report section in `report/sections/`, numbered like `report/outline.md`
  (01 intro, 02 Q1, 03 Q2, 04 Q3, 05 approach, 06 results, 07 limits, 08 conclusion). Each has owner, page budget,
  headings and "TBD" slots. No content was written for the owners: each owner writes their own words.
- **First integrator check:** Q1 (`02-q1-rnns.md`). 9 issues in `report/integrator-checks.md`, 4 must be fixed
  before the final PDF (sources read from abstracts only, a claim about S1 that does not exist yet, two uncited claims).
- Not done: the ACL LaTeX/PDF. The team decides Overleaf or repo first.

## How to check it
- Open `report/sections/` and compare the file list with the table in `report/outline.md`.
- Recompute the Q1 worked example: `python3 -c "import math; h=0
for x in (1,0,0): h=math.tanh(0.5*x+0.8*h); print(round(h,4))"` gives 0.4621, 0.3537, 0.2757.

## Glossary (every technical term in one line)
- Integrator: the person who checks that every claim in the report traces to a read source or an evidence file.
- Evidence file: a saved output in `evidence/` (or a row in `experiments/log.md`) that a report number comes from.
- TBD slot: a marked gap where a result will go once it exists; never filled with a guess.
- Skeleton: section headings and notes with no prose yet.
- Honesty issue: a sentence that claims more than we have (e.g. present tense for work not done).

## Viva practice
Viva practice: pending

## Sources used
- AGENTS.md (repo rules for evidence and citations), report/outline.md, knowledge/reading-list.md.
