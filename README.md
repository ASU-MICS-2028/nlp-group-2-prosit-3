# Ayamra Dictation: Speech-to-Text for African Hospitals (ICS554 Prosit 3)

A study and prototype for Ayamra, a hospital network that wants doctors to dictate notes and get transcripts.
We ask whether RNNs (the consultant's advice) are the right tool for AfriSpeech-200, and what we would recommend instead.

- **GitHub:** https://github.com/ASU-MICS-2028/nlp-group-2-prosit-3 (also goes on page 1 of the report and slides)
- **Team:** Perfect, Opei, Elise, Nana (ICS554, Ashesi)
- **Start here:** [knowledge/understanding.md](knowledge/understanding.md) explains the ask and the mental model.
- **How to run:**
  - Tests: `pip install -r requirements.txt` then `pytest`
  - Demo page: `pip install -r requirements-model.txt`, then from `src/`: `DEMO_MODEL=openai/whisper-small python -m demo.app` (`DEMO_MODEL=stub` needs no download). Accepts WAV, FLAC, MP3, OGG; M4A, AAC and WEBM also need the `ffmpeg` program (already on Colab). Recordings up to 60 minutes (`DEMO_MAX_MINUTES` changes this).
  - Score a model on clips: `python -m evaluation.run_eval manifest.csv --model openai/whisper-small --out evidence/<run-name> --by accent` (manifest columns: `id, audio_path, reference, accent, domain`)

Current stage → see [PLAN.md](PLAN.md)

## From Prosit 3 to the final project
We continue this repo for the final project: a speech-to-clinical-note pipeline for Twi and accented English that
fine-tunes Whisper and measures omitted and invented facts. It picks up the open Prosit 3 items C2 (fine-tuning) and C1
(wider test set). Start with [docs/final-project-brief.md](docs/final-project-brief.md) and ADR-7 in
[docs/decisions.md](docs/decisions.md); tasks are the "Final project" section of [PLAN.md](PLAN.md).
