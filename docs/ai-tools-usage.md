# AI tools usage (one line per use)

| Date | Person | Task | Tool | What the person checked |
|---|---|---|---|---|
| 2026-11-19 | Perfect | Repo skeleton and knowledge/understanding.md | Claude Code | TBD: read every file and ran the self-test |
| 2026-11-24 | Elise | M0 ADR-2 pilot clip proposal and PR handoff | Codex | Elise confirmed the split, accent, domain, reference transcript, and audio playback in Hugging Face. |
| 2026-11-24 | Opei | E1 WER code, tests, learnings note, ADR-3 draft | Claude Code | TBD: read every line, re-work the 5 viva answers by hand |
| 2026-11-24 to 2026-11-30 | Nana | ADR-4 draft; M3 input checks, stub pipeline and tests; learnings/demo-deploy.md | Claude Code | TBD (Nana): read every line, run the tests, check each ADR-4 claim against the docs |
| 2026-12-01 | Perfect | ADR-1 model choice: read AfriSpeech-200 Table 4 and model cards, drafted ADR-1 and learnings/models.md | Claude Code | TBD: open Table 4 in the PDF and confirm the quoted numbers |
| 2026-12-01 | Perfect | Q1 section draft (RNNs, LSTM, CTC) + 5 sources confirmed from abstracts | Claude Code | TBD: read each abstract, rewrite draft in own words; worked example re-computed in Python |
| 2026-12-01 | Opei | M3 Gradio page, Whisper adapter, eval runner (covering Nana) | Claude Code | TBD: run the demo with whisper-small on the laptop and read every line |
| 2026-12-01 | Opei | C1/S1 WER report tool (evaluation.report), tests, notes | Claude Code | TBD: run it on the S1 CSVs and check one group WER by hand |
| 2026-12-01 | Nana | R1 report section skeletons + integrator check of Q1 (02-q1-rnns.md) | Claude Code | TBD: re-read each Q1 issue against the draft; re-run the worked example by hand |
| 2026-12-01 | Nana | R1 viva practice: 5 questions with answers in learnings/report-integration.md | Claude Code | TBD: read each answer against the files it cites, then add 'checked by' |
| 2026-12-01 | Perfect | M2: found pilot clip via parquet text columns, wrote src/models/transcribe.py + tests, ran whisper-small twice, logged m2-pilot-1/-2, journey file | Claude Code | TBD: read transcribe.py, re-check WER 3/5 by hand from the evidence file |
| 2026-12-01 | Perfect (covering Elise) | D1: wrote src/manifest/make_manifest.py + tests, built 20-clip manifest, checked speakers and transcript artefacts | Claude Code | TBD: Elise reviews selection rule and artefact list |
| 2026-12-03 | Elise | D1 review: independent selection script (branch d1-subset-manifest, not merged), comparison with Perfect's manifest, review notes | Claude Code | Elise ran the export and selection herself; same 20 ids as evidence/d1-manifest.csv. TBD: read src/manifest/make_manifest.py line by line |
| 2026-12-04 | Perfect | S1 step 2: RNN/CTC code, training script, Colab notebook, tests, smoke run, learnings/lessons.md; Q1 fixes (2026-12-02/03) | Claude Code | TBD: read rnn_ctc.py and train_rnn.py, run the notebook, check lessons.md |
| 2026-12-04 | Nana | R1 integrator check of M2/D1/S1 results evidence (WER recomputed from CSVs) | Claude Code | TBD: re-run `python -m evaluation.wer evidence/s1-whisper-small-d1.csv`; read issues 1-11 against the CSV |
| 2026-12-04 | report compiler | R1 full report draft (report/full-draft.md) from PDF Section A + repo evidence; per-clip spread script + evidence; architecture figures (report/figures/make_figures.py) | Claude Code | TBD: check every row of the claim-to-evidence map; re-run experiments/per_clip_spread.py; check each figure box against the code |
| 2026-12-05 | Nana | R1 full draft wording fixes (#23): accent-robustness claim tied to training data not architecture, benchmark wording, 29/99 errors, Q3 CHECK markers, scope sentence | Claude Code | TBD: Elise reviews the changed sentences against Table 2 and the sensitivity file |
| 2026-12-05 | Opei | M3: demo accepts MP3/M4A/OGG/FLAC/WEBM via ffmpeg fallback in src/demo/audio_checks.py + 9 tests | Claude Code | TBD: upload a real phone voice note in Colab and check the converted note appears |
| 2026-12-05 | Elise | D2: dev/train duplicate check (src/manifest/dev_train_duplicates.py + 6 tests, evidence, learnings/data.md) | Claude Code | Elise ran the script on the real data (audio hash identical to the 2026-12-04 manual check); TBD: read the script line by line |
| 2026-12-05 | Perfect | S1 result: checked and logged the Colab RNN run, filled report TBDs, licence check, ADR-6, ear-check note | Claude Code (Perfect ran Colab and listened to 4 clips) | TBD: read the filled report sentences |
| 2026-12-05 | Elise | Q3 section (report/sections/04-q3-recommendation.md, full-draft.md A.4): Claude Code gave sentence starters and facts per paragraph, Elise wrote each paragraph, Claude corrected wording and checked every number against evidence; 5 viva Q&A drafted by Claude in learnings/data.md | Claude Code | Elise wrote the text; numbers re-checked against evidence files in the session. TBD: Elise checks the viva answers and adds 'checked by' |
