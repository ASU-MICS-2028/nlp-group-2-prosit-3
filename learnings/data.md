# Learnings: data

Owner: Elise   Backup: Perfect

## What was done

- **Pilot clip (M0, ADR-2):** in the Hugging Face viewer, each row pairs a recording with a reference transcript.
  The `accent` and `domain` columns let us find clips for one accent and speaking context. Elise played the proposed
  clinical Setswana clip ("rickets in growing children...") and read its transcript. Perfect used it for M2.
- **Evaluation subset (D1):** two small scripts make the 20-clip subset reproducible without committing any audio.
  1. `src/data/export_metadata.py` reads only the text columns (`audio_id, transcript, accent, domain, duration`)
     of the 6 dev parquet files of `evie-8/afrispeech-200` and writes `data/dev-metadata.csv` (git-ignored).
     Parquet is stored column by column, so the audio column is never downloaded.
  2. `src/data/select_subset.py` keeps clinical Setswana rows with a non-empty transcript, drops the pilot clip,
     sorts by `audio_id`, then picks 20 with seed 42. It writes IDs and labels only (no transcripts) to
     `evidence/d1-manifest-seed42.csv`, with `source_file` so `models.transcribe --file` can find each clip.
- **Result:** dev has 3227 clips; 146 are eligible; 20 selected (239 s of audio). Re-running gives a byte-identical
  file. All Setswana-clinical clips are in `dev-00000`, because the dataset groups clips by accent.
- **Failure paths handled:** too few eligible rows, duplicate `audio_id`, empty transcript, missing column in a
  parquet file (pyarrow silently skips unknown column names, so we check ourselves), no files for a split.

## How to check it

```
python3 -m pytest -q tests/test_select_subset.py tests/test_export_metadata.py      # 8 passed, no network
PYTHONPATH=src .venv/bin/python -m data.export_metadata --split dev --out data/dev-metadata.csv
PYTHONPATH=src .venv/bin/python -m data.select_subset data/dev-metadata.csv /tmp/check.csv
shasum -a 256 /tmp/check.csv evidence/d1-manifest-seed42.csv                          # must match
```
Full run record: `evidence/d1-subset-run.txt`.

## Glossary

- Reference transcript: the dataset's written text for a recording, used to check the model's output.
- Pilot clip: one recording used to check that the workflow runs; kept out of the evaluation subset.
- Manifest: a list of which clips are in our subset (IDs + labels), so everyone uses exactly the same clips.
- Seed: a fixed starting number for the random generator, so "random" picks are the same every time.
- Parquet: a file format that stores data column by column, so you can read some columns and skip others.
- Split (train/dev/test): parts of a dataset kept apart so a model is never scored on data it learned from.
- Eligible row: a clip that passes the ADR-2 filter (clinical, Setswana, not the pilot, has a transcript).

## Viva practice: pending

## Sources used

- [evie-8 AfriSpeech-200 on Hugging Face](https://huggingface.co/datasets/evie-8/afrispeech-200): viewer + parquet files
- Python docs, `random` module (`random.Random`, `sample`)
- PyArrow docs, `pyarrow.parquet.ParquetFile`
