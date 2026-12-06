# Learnings: data

Owner: Elise   Backup: Perfect

## What was done

In the Hugging Face viewer, each row pairs a recording with a reference transcript. The `accent` and `domain` columns let us identify clips for a specific accent and speaking context. Elise played the proposed clinical Setswana clip and found its reference transcript.

### D1: the 20-clip evaluation subset (built by Perfect covering for Elise, 2026-12-01; reviewed by Elise 2026-12-03)
- Script: `src/manifest/make_manifest.py`. It reads only the text columns of every `dev` parquet file (no audio),
  keeps clinical Setswana clips, drops the M2 pilot clip, sorts by `audio_id`, and picks 20 with `random.Random(42)`.
  Then it saves only those 20 clips as 16 kHz mono WAV in `data/d1/clips/` (git-ignored) with `data/d1/manifest.csv`.
- Counts: `dev` has 3,227 clips; 146 are clinical Setswana (pilot excluded), so ADR-2's 20 is possible.
- Findings (evidence/d1-manifest-build.txt):
  - The 20 clips come from only **4 speakers** (9, 5, 3, 3 clips): results describe these speakers, not all
    Setswana speakers. The dataset seems ordered by speaker (all 20 came from one file).
  - **Reference transcripts have text-extraction artefacts**: at least 8 of 20 have words glued together
    ("Ifneeded", "ondisposable", "andinfiltrates"...), and one is junk ("Com pdf products 1302946g."). A model that
    hears "if needed" correctly is still scored wrong, so WER is pushed up for EVERY model. References were not
    edited; how to handle this is an evaluation decision (ADR-3, Opei).
  - Speaker labels: Setswana from South Africa (ZA) and Botswana (BW); one speaker_id is labelled male on 2 clips and
    female on 3, so the metadata is noisy.
  - Listening (Perfect, by ear): "full stop" is said out loud; the voices sound South African, consistent with the
    labels. Anecdotal, one listener: never used as a result.
- Reproduce: `PYTHONPATH=src .venv/bin/python -m manifest.make_manifest --out data/d1` (about 3 minutes).

### D1 review (Elise, 2026-12-03)
- Elise wrote her own selection script from ADR-2 without reusing Perfect's code (branch `d1-subset-manifest`,
  not merged so the repo keeps one D1 script). It picked the **same 20 clips in the same order** as
  `evidence/d1-manifest.csv`. Same counts: 3,227 dev clips, 146 eligible. Details: `evidence/d1-independent-check.txt`.
- Meaning: the selection rule is coded correctly. It does NOT show that the rule is a good choice, because a mistake
  in the rule would be shared by both scripts.
- Not re-checked by Elise: the 4-speaker count, the transcript artefacts, the WAV export.
- Open question for the team: `evidence/d1-manifest.csv` holds the reference transcripts in a public repo.
  Check the dataset licence on the card before the final repo check (unverified).

### Dev/train duplicates (D2, Elise, 2026-12-05)
- Question: Perfect's ADR-5 check (`evidence/adr5-train-check.txt`) found 1 D1 test clip id inside `train`. How many
  dev clips are in train in total, and are they really the same recording?
- Script: `src/manifest/dev_train_duplicates.py` (6 tests). Evidence: `evidence/dev-train-duplicates.txt` and
  `evidence/dev-train-duplicates.csv` (73 rows, ids and labels only, no transcripts).
- Result: **73 dev clips are also in train.** All 73 have the same path, transcript and duration; for the one D1
  test clip (`de0b1ee6...`) the audio bytes are identical (same SHA-256). So they are the same recordings.
- But the labels differ: **0 of 73 keep the same `speaker_id`**, and **69 of 73 get a different accent**
  (e.g. setswana in dev, swahili in train). Domain labels match.
- What it means:
  - "No test speaker appears in train" (checked by `speaker_id`) is true but NOT proof that the splits are clean:
    relabelled copies hide from a speaker check. Only comparing content (path, then audio bytes) finds them.
  - S1: Perfect's training code already excludes the test ids and test transcripts, so the RNN cannot train on
    `de0b1ee6`. whisper-small is not trained on this data, so its WER is unaffected.
  - C1 wider test set (from `dev`): must exclude all 73 ids, or the RNN may be scored on clips it trained on.
  - Report limits: duplicated clips across splits with inconsistent accent labels also make per-accent results
    less trustworthy.
- Agreement: my train-size and speaker numbers (611 clinical Setswana clips, 1.78 h; 0 test speakers in train)
  matched Perfect's ADR-5 check exactly, so I did not commit a second copy of that check.
- Not checked: audio bytes of the other 72 duplicates (same path + transcript + duration only); why the dataset
  has these duplicates (we did not find an explanation on the card; unverified).

## How to check it

Open the viewer, select `dev`, and find the clinical Setswana row whose transcript starts with “rickets in growing children.” Play its audio and read the `transcript` column.

## Glossary

- Reference transcript — the dataset's written text for a recording, used to check the model's output.
- Pilot clip — one recording used to check that the workflow runs.
- Manifest — a CSV listing each clip's id, audio file path and reference transcript; the input to evaluation.run_eval.
- Seed — a fixed number that makes a "random" choice repeatable: same seed, same 20 clips on any machine.
- Parquet — a column-based file format: you can read just the text columns without downloading the audio.
- Text-extraction artefact — a mistake in the reference text itself (e.g. two words glued together), not in the speech.

- Duplicate across splits: the same recording stored in two splits (here dev and train), often with different labels.
- Data leakage: test information reaching training, so the score looks better than the model really is.

## Viva questions

Data (D1, D2): viva practice pending.

### Viva practice: Q3 recommendation (AI draft, checked by: nobody yet)
Answers use only report/sections/04-q3-recommendation.md, the evidence files it cites, and Olatunji et al. (2023).

1. Q: Your recommendation says Whisper, but you only measured Whisper. How do you know an RNN would not do better?
   A: We measured both on the same 20 clips with the same scoring: whisper-small 0.3065 zero-shot, our small
   BiLSTM + CTC 1.0217 after training from scratch on about 5 hours (only 23 of 323 words right). That shows our
   small RNN with our budget did much worse, not that every RNN would. The wider reasons are R1 (no labelled data
   needed to start) and R3 (pre-training on varied speech copes with accents, Olatunji et al. 2023 Table 4).
   Section 4.3 says what would change our mind: an RNN with a lower WER on a larger, independently checked test set.

2. Q: WER 0.3065. Does that mean one word in three was wrong?
   A: No. WER = (S + D + I) / N, counted against the reference words. We had S 46, D 1, I 52, N 323, so
   (46 + 1 + 52) / 323 = 99 / 323 = 0.3065. More than half of the errors (52) are insertions, extra words the model
   added, such as spoken "full stop". So it is about one error per three reference words, not one wrong word in three.

3. Q: Table 4 compares whisper-small with wav2vec2. Why does that not prove transformers beat RNNs?
   A: Both models are transformers, so architecture does not change between them; what changes is the training
   data (wav2vec2-large-960h: audiobooks; Whisper: large, varied audio). That is a confounded comparison for the
   architecture question, so it only shows that varied pre-training data helps with accents (0.391 vs 0.717).
   The S1 comparison (same clips, same scoring) is the one designed to test the architecture.

4. Q: If Whisper is "accurate enough", why must a clinician check every transcript?
   A: Some errors change the clinical meaning and still read fluently, for example "suppository" became
   "supervisory" (evidence/s1-whisper-small-d1.csv). A busy reader may not notice, so the system makes a draft,
   never a final record.

5. Q: What do the 73 duplicates have to do with your recommendation?
   A: In 4.3 we say Ayamra needs a test set checked for duplicates against the training data. We found 73 of the
   3,227 dev clips also in train, as the same recordings with different speaker and accent labels
   (evidence/dev-train-duplicates.txt). If Ayamra fine-tunes Whisper and tests on data that overlaps its training
   data, the WER would look better than it really is.

## Sources used

- [AfriSpeech-200 Dataset Viewer](https://huggingface.co/datasets/evie-8/afrispeech-200)
