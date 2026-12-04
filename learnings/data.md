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

## How to check it

Open the viewer, select `dev`, and find the clinical Setswana row whose transcript starts with “rickets in growing children.” Play its audio and read the `transcript` column.

## Glossary

- Reference transcript — the dataset's written text for a recording, used to check the model's output.
- Pilot clip — one recording used to check that the workflow runs.
- Manifest — a CSV listing each clip's id, audio file path and reference transcript; the input to evaluation.run_eval.
- Seed — a fixed number that makes a "random" choice repeatable: same seed, same 20 clips on any machine.
- Parquet — a column-based file format: you can read just the text columns without downloading the audio.
- Text-extraction artefact — a mistake in the reference text itself (e.g. two words glued together), not in the speech.

## Viva questions

Elise will write the five questions and answers as the data work progresses.

## Sources used

- [AfriSpeech-200 Dataset Viewer](https://huggingface.co/datasets/evie-8/afrispeech-200)
