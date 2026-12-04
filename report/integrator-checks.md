# Integrator checks (every report claim vs a source we read or a file in evidence/)

Integrator: Nana. Nana's own sections are checked by Elise (PLAN.md, Roles).
How: read every sentence; for each claim ask "which citation or evidence file backs this, and has someone read it?";
recompute every number. Issues go to the section owner; the owner fixes, then ticks the row here.

Severity: blocks final (must fix before the PDF) | honesty (claim says more than we have) | missing citation |
check claim | minor | viva risk (correct, but the owner must be able to explain it).

## Section 2 (Q1): report/sections/02-q1-rnns.md, owner Perfect
Checked 2026-12-01 by Nana with Claude Code. Numbers recomputed in Python: worked example gives 0.4621, 0.3537,
0.2757 (matches the table); 0.8^50 = 1.43e-5 (matches "about 0.00001"). CTC example `h h e - l l - l o o` -> `hello`
is correct. Not checked: the papers themselves (we had only the abstracts, same as the author).

| # | Line | Issue | Severity | Fixed? |
|---|---|---|---|---|
| 1 | 3-5, 82-91 | All 5 sources confirmed from abstracts only (knowledge/reading-list.md: full text not read); owner checklist unticked; checked by nobody | blocks final | no |
| 2 | 69-70 | "Our own small LSTM + CTC model (task S1) follows exactly the pipeline": S1 does not exist yet. Say "will follow", or update after S1 | honesty | yes (fixed: "will follow", 2026-12-02) |
| 3 | 73-74 | "RNN must process frames one after another, so training cannot be spread...": no citation, and it is the key Q2 argument. Candidate: Vaswani et al. 2017, Attention Is All You Need (check it exists, then read the intro) | missing citation | yes (fixed: Vaswani 2017 cited, 2026-12-02) |
| 4 | 75-76 | "accented, clinical, labelled speech is scarce": no citation. Candidate: Olatunji et al. 2023 (AfriSpeech-200), already on the reading list | missing citation | yes (fixed: Olatunji 2023 cited, 2026-12-02) |
| 5 | 43 | "keeps the error signal from vanishing or exploding": check the LSTM abstract supports "exploding"; else drop it | check claim | yes (fixed: "exploding" dropped, 2026-12-02) |
| 6 | 52-53 | Bidirectional LSTMs uncited. Graves et al. 2013 (already cited) used them; original candidate Schuster and Paliwal 1997 (check it exists) | minor | yes (fixed: Graves 2013 cited, 2026-12-02) |
| 7 | 50-51 | Spectrogram features uncited; likely fine as common knowledge | minor | no |
| 8 | 36 | Vanishing gradient: the factor is really W_h times the tanh slope, not only 0.8. Fine for readers; owner must explain it in the viva | viva risk | yes (fixed: sentence added, 2026-12-02) |
| 9 | whole | About 940 words + equation + table; fit to 1.25 pages unverified until the ACL template exists | check when built | no |

Verdict: not ready for the final report until 1-4 are fixed. No factual error found within what the abstracts show.

## Sections 1, 3-8
Not checked yet (skeletons only, 2026-12-01).
