# PLAN (the ONLY place for tasks, owners, blockers and status)

Status values: todo | doing | blocked | done. Stage: day 0 (repo setup). Target date: TBD. The team confirmed the roles below.

## Roles (owner / backup)
| Area | Owner | Backup |
|---|---|---|
| Data | Elise | Perfect |
| Models | Perfect | Elise |
| Evaluation | Opei | Nana |
| Demo + deployment | Opei (covering Nana from 1 Dec) | Nana |
| Integrator (checks every report claim vs evidence) | Nana (Elise checks Nana's own numbers) | |
| Final repo check sign-off | Elise | |

Cover note (1 Dec): Nana's laptop is broken, so Opei covers every row Nana owns until Nana is back. Nana's name stays in brackets so the work can be handed back.

Rotation rule: everyone runs the whole pipeline once on 10 clips and writes one Section B paragraph about a stage they don't own.

## Why S1, C1 and C2 moved (proposed 2026-11-24 by Opei; team to agree on this PR)
- **S1 is now Must.** Q2 promises "citations AND our own measurement" (knowledge/understanding.md). If S1 is cut,
  Q2 has no measured RNN-vs-transformer result of our own and rests on papers alone.
- **C2 (fine-tuning) and C1 (per-accent, clinical vs general) are now Should.** The brief is titled "Supervised Speech
  Recognition with Transformers", its learning outcomes say "construct, **train**, evaluate, and deploy" and
  "propose ... novel ideas for building contextually relevant NLP solutions for **Africa**". Keeping both in the
  cut-first tier risks dropping exactly what the brief stresses.
- C3 (deployment) stays Could. IDs are unchanged so links elsewhere still work.

## Must
| ID | Task | Owner | Blocked-by | Done-when | Status |
|---|---|---|---|---|---|
| M0 | Decision spike (2 h max): model, subset, WER method, demo tool | all | none | 4 ADRs in docs/decisions.md | doing |
| M1 | Report answers Q1-Q3 with citations | Q1 Perfect, Q2 Opei, Q3 Elise | none (write skeleton day 1) | outline slots filled, every claim cited | doing (Q1 AI draft: report/sections/02-q1-rnns.md; Q3 full draft by Elise 2026-12-05: report/sections/04-q3-recommendation.md, copied into full-draft.md A.4; open checks listed in its Notes) |
| D1 | Subset loader + manifest script (no audio committed) | Perfect (covering for Elise, 1 Dec; Elise reviews) | M0 | script reproduces the subset from a seed | done, reviewed by Elise 2026-12-03 (same 20 clips from an independent script: evidence/d1-independent-check.txt; src/manifest/make_manifest.py; 146 eligible, 20 chosen with seed 42, 4 speakers; reference artefacts found, see learnings/data.md; evidence/d1-manifest-build.txt) |
| D2 | Dev/train duplicate check (same recording in both splits) | Elise | D1 | count, proof (path + transcript + duration; audio hash for test clips), ids list for C1/S1 | done (73 dev clips also in train, relabelled: 0 same speaker_id, 69 different accent; 1 is D1 test clip de0b1ee6, audio identical; evidence/dev-train-duplicates.txt, .csv) |
| E1 | WER function + pytest, works on a fake CSV | Opei | none | tests pass on the worked example in knowledge/understanding.md | done (branch e1-wer; evidence/e1-wer-pytest.txt) |
| M2 | One real AfriSpeech clip transcribed, WER measured | Perfect | M0, D1 (fallback: any public sample clip) | row in experiments/log.md + file in evidence/ | done (m2-pilot-1/-2: WER 0.600 on 1 pilot clip; workflow check only) |
| M3 | Small demo (audio in, text out) | Opei (for Nana) | M2 (fallback: stub model) | demo runs; bad-audio and empty-transcript cases handled | doing (input checks + stub merged in #2; Gradio page + Whisper adapter in #9; whisper-small ran end to end in Colab on 1 self-recorded clip, evidence/m3-whisper-small-colab-run1.txt; accepts MP3/M4A/OGG/FLAC/WEBM via ffmpeg and recordings up to 60 min, evidence/m3-audio-formats-pytest.txt) |
| R1 | Report assembly: section skeletons, integrator checks (every claim vs evidence), intro + conclusion | Nana (Elise checks Nana's sections) | none | every section file exists; every section has a row in report/integrator-checks.md with all issues fixed | doing (skeletons in report/sections/; Q1 checked 2026-12-01: 9 issues sent to Perfect; M2/D1/S1 results evidence checked 2026-12-04: WERs reproduced, 11 issues in report/integrator-checks.md; D1 review PR #17 approved; full report draft Section A + B in report/full-draft.md, 2026-12-04, AI draft, RNN row and 3 decisions TBD) |
| M4 | Q4 section: can we build it | Opei (for Nana) | M2, M3 | written with evidence links | todo |
| S1 | Small RNN/CTC baseline vs pretrained transformer, SAME subset, split, metric | Perfect + Opei | D1, M2, E1 | done (whisper-small s1-whisper-d1 WER 0.3065; our RNN s1-rnn-d1 WER 1.0217; same 20 clips, hardware and seed in experiments/log.md) |

## Should
| ID | Task | Owner | Blocked-by | Done-when | Status |
|---|---|---|---|---|---|
| C2 | Fine-tuning | Perfect | S1 | measured WER change | todo |
| C1 | Per-accent and clinical vs general analysis | Opei | S1, a wider test set (D1 has one accent and one domain) | table in report + evidence | doing (report tool ready; on D1 it gives one row per group, so no comparison yet; wider-set plan in learnings/evaluation.md, proposed to the team 5 Dec) |

## Could (cut from the bottom first)
| ID | Task | Owner | Blocked-by | Done-when | Status |
|---|---|---|---|---|---|
| C3 | Deployment | Opei (for Nana) | M3 | reachable demo | todo |

## Final project (proposed 2026-12-15, see docs/final-project-brief.md and ADR-7; continues Prosit 3 S1/C1/C2)
| ID | Task | Owner | Blocked-by | Done-when | Status |
|---|---|---|---|---|---|
| F0 | Feasibility checks: Twi data licence, LoRA on T4, note LLM | Perfect | none | each check has a source or a Colab log in evidence/ | doing (search summaries only: evidence/f0-feasibility-checks.md; nothing run yet) |
| F1 | Test set: 15-20 role-played scenarios with gold fact lists, recorded in Twi, English, mixed | Elise | none | manifest + gold facts script, no audio committed | todo |
| F2 | LoRA fine-tune of Whisper-small vs zero-shot | Perfect | F0 checks 1-2 | WER/CER change on F1 in experiments/log.md | todo |
| F3 | Note generator (transcript only, links to segments) | Perfect | F0 check 3, ADR-8 | notes for all F1 clips | todo |
| F4 | Fact scoring: recall, inventions, critical errors, hand-scored sample | Opei | F1, F3 | scores + agreement in evidence/ | todo |
| F5 | Ethics section and literature | Elise + Nana | none | cited sources in knowledge/reading-list.md | todo |
| F6 | Report (4-7 pages) incl. each member's contribution; repo link on page 1 | Nana | F2, F4 | PDF in report/ | todo |

## Deliverables checklist
| Item | Owner | Proof file | Status |
|---|---|---|---|
| Code on GitHub | Elise | repo URL in README | todo |
| GitHub link on page 1 of slides | Nana | slides/Prosit3_Group2_Presentation.pptx (slide 1) | done (deck added 5 Dec by Opei, covering Nana) |
| GitHub link on page 1 of report | Nana | report PDF | todo |
| Report under 10 pages, ACL-style (PDF: "similar to ACL or other NLP publications"; we use the official ACL template) | Nana | report PDF | todo |
| Report content: answers Q1-Q4 with a scholarly case (rubric: Section A 20%) | all, split per outline | report/outline.md | todo |
| Report: implementation and results (rubric: Section B 20%) | all, split per outline | evidence/ + experiments/log.md | todo |
| Report: writing quality (rubric: 5%) | Nana (integrator) | final PDF | todo |
| Slides uploaded to Canvas | Nana | Canvas receipt screenshot in evidence/ | todo |
| Report uploaded to Canvas | Nana | Canvas receipt screenshot in evidence/ | todo |
| Viva prep: each person can walk through their area | each | learnings/<area>.md | todo |
| Final repo check (no secrets, README and PLAN current) | Elise, second person signs off | note in this table | todo |
