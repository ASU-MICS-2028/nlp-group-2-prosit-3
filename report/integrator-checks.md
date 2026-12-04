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

## Results evidence (M2, D1, S1 whisper-small): experiments/log.md + evidence/, owner Perfect (D1 for Elise)
Checked 2026-12-04 by Nana with Claude Code. What was recomputed, with `python -m evaluation.wer` and
`count_errors` on the committed CSVs (no model re-run, no audio):
- m2-pilot-1 and m2-pilot-2: 0.6000 (N=5, S=1, D=0, I=2) both; hypotheses identical. Matches the log.
- s1-whisper-d1: 0.3065 (99/323: S46 D1 I52). Matches the log and the summary file.
- Manifest vs results: 20 clips each, same ids, references identical; the M2 pilot clip is not in the subset
  (no test-set leak); total audio 239.0 s, longest clip 26.0 s (under Whisper's 30 s window).
- The three clinical errors quoted in the log (suppository->supervisory, loop->lube, metastases->matters) appear in
  the hypotheses. The 0.7 min run time matches 43.9 s in the log file.
Not checked: the audio itself (nobody re-listened), the model run (taken from the log files), make_manifest.py
re-run (needs the parquet download), diagnostic B's un-glue list.

| # | Where | Issue | Severity | Fixed? |
|---|---|---|---|---|
| 1 | log s1-whisper-d1, sensitivity.txt | Diagnostic A only drops "full stop(s)" and "comma" (regex in experiments/s1_sensitivity.py line 20). The hypotheses also contain spoken punctuation it misses: "coma" x4, "hyphen", "underscore", "full stock", "full stone", "for stock" (about 12 more words). So 0.2755 understates how much of the WER is spoken punctuation. Either widen the rule (and say so) or report A as "a lower bound" | check claim | no |
| 2 | s1 CSV, 1 clip ("specimen of the uterus cervixand adnexa...") | One clip gives 24 of the 99 errors (S10 I14); per-clip errors: 24, 9, 9, 8, 7, then 4 or fewer. With 20 clips, one clip moves the WER a lot. Report should show per-clip spread or say this | honesty | no |
| 3 | D1 build + log | Narrow test set: 1 accent label (Setswana), clinical only, 4 speaker ids, 9 of 20 clips from one speaker, 323 words, about 4 min of audio. Any report sentence must say "on 20 clinical Setswana clips", never "on African accents" or "on AfriSpeech". Section 7 must list this | honesty | no |
| 4 | D1 build | Junk reference "Com pdf products 1302946g." is in the test set. The model wrote "on pdf products 1302946g full stock", so the speaker read the junk text aloud: not clinical speech. Team decides keep or drop (via an ADR), and the report says which | check claim | no |
| 5 | s1 CSV | Errors that are not real mistakes under ADR-3: US vs UK spelling (tumour->tumor, grey->gray), abbreviations ("acute mi" -> "acute myocardial infarction", 1 S + 2 I). Whether the speaker said "MI" or the full words needs a listen. Worth naming in Section 6 next to the number-format issue | check claim | no |
| 6 | s1 CSV | A real and dangerous clinical error not in the log's list: "a v nodal" (atrioventricular) -> "actual ventricular". Good example for Section 6.3 / 7 | minor (use it) | no |
| 7 | log s1-whisper-d1 | D1 review: Elise's independent script picked the same 20 clips in the same order (PR #17, approved by Nana 2026-12-04; Nana re-checked the SHA-256 and the 20 ids). #17 merged 2026-12-04 (51a9c4b). Not covered by either check: speaker count (3) and transcript artefacts (4) | blocks final until #17 merged | yes (#17 merged 2026-12-04) |
| 8 | m2-pilot-1 log + txt | Log says 5.4 min = load 60.6 s + transcribe 263.1 s, but the txt says transcribe "(includes model load)", so the load may be counted twice (then about 4.4 min). Timing only, not WER | minor | no |
| 9 | report (future) | AfriSpeech paper's whisper-small clinical test WER (0.455, ADR-1) is NOT comparable with our 0.3065: different split (test vs our 20 dev clips), different normalisation. Report must not put them side by side as if comparable | honesty | no |
| 10 | S1 fairness | whisper-small ran on an Apple M4 CPU; the RNN will train on Colab (ADR-5). WER is still comparable (same 20 clips, same scoring), run time is not. Log both hardware values | minor | no |
| 11 | evidence/d1-manifest.csv | Holds the dataset's reference transcripts in our public repo (raised by Elise in PR #17). Read the licence on the dataset card before the final repo check; nobody has checked it yet (unverified) | check claim | no |

Verdict: the numbers in the log are reproduced exactly from the committed CSVs. Before they go in the report:
check the licence (11), decide 4, and word 3 and 9 honestly. 1 and 2 change how the diagnostics are described.

## Sections 1, 3-8
Not checked yet (skeletons only, 2026-12-01).
