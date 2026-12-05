# Learnings: demo and deployment

Owner: Nana (Opei covering from 1 Dec, Nana's laptop is broken)   Backup: Opei

## What was done
- **#2 (Nana):** input checks (`src/demo/audio_checks.py`) and the pipeline (`src/demo/pipeline.py`) with a stub model.
  Every recording is checked (missing/empty file, unreadable, too long, silent), stereo is mixed to mono and the
  sample rate is converted to 16 kHz. Failures become a plain message, never a crash.
- **This change (Opei):**
  - `src/demo/app.py`: the Gradio page (ADR-4, proposed). Upload or record, press Transcribe, see the draft transcript,
    the draft warning and what the input checks changed.
  - `src/demo/whisper_model.py`: the real model (ADR-1, proposed: `openai/whisper-small`, zero-shot) behind the same
    `(samples, sample_rate) -> text` shape as the stub, so nothing else changes. Pick the model with `DEMO_MODEL`.
  - `src/evaluation/run_eval.py`: runs any model over a manifest of clips and scores it with our WER code (for M2, S1, C1).

- **More audio formats (Opei, 5 Dec):** the page only accepted what soundfile reads (WAV, FLAC, OGG, MP3), so a
  phone voice note (M4A/AAC) or a browser recording (WEBM) failed. Now `read_audio` tries soundfile first and, if it
  cannot read the file, converts it to WAV with the **ffmpeg** program, then runs the same checks as before
  (mono, 16 kHz, length, silence). A note on the page says the file was converted. If ffmpeg is missing, the
  message says so instead of a vague "could not read". Colab already has ffmpeg; on Windows/Mac install it once.
- **Long recordings (Opei, 5 Dec):** the limit was 60 seconds, so a 41-minute recording was refused. The limit is now
  60 minutes (change it with `DEMO_MAX_MINUTES`). Length does not change accuracy because Whisper already reads the
  audio 30 s at a time (`CHUNK_SECONDS`); it only costs time and memory. Measured here with the stub model: a 41 min
  stereo 44.1 kHz M4A took 11 s to convert and check and used about 1.7 GB of memory at peak (Colab has about 12 GB).
  Above 5 minutes the page warns that it will take a while. Use a GPU runtime in Colab for long files.

## How to check it
```
pip install -r requirements.txt && pytest                       # tests, no model download
pip install -r requirements-model.txt
cd src && DEMO_MODEL=stub python -m demo.app                    # page at http://127.0.0.1:7860
cd src && DEMO_MODEL=openai/whisper-small python -m demo.app    # real model; first run downloads it
```
Screenshot with the stub model: `evidence/m3-demo-stub-screenshot.png`.

## Glossary
- Gradio: a Python library that builds a web page around a function (here: audio file -> transcript).
- Stub model: a fake model that returns a fixed text, so the page can be built before the real model exists.
- Zero-shot: using a pretrained model as it is, with no training on our data.
- Chunking: Whisper reads 30-second windows, so longer audio is cut into 30 s pieces and the texts are joined.
- ffmpeg: a free command-line program that converts between almost all audio and video formats.
- Codec / container: the codec is how the sound is compressed (AAC, Opus, MP3); the container is the file wrapper (.m4a, .webm).
- Sample rate: how many numbers per second describe the sound; Whisper expects 16,000.

## Viva questions (optional, see PR #5)
1. Q: Why does the demo start with a stub model by default?
   A: So the page always opens, even on a laptop with no internet or no model downloaded. The real model is one setting away.
2. Q: Why is every transcript labelled DRAFT?
   A: WER on clinical speech is far from zero (0.455 for zero-shot whisper-small in the AfriSpeech paper's Table 4), and one wrong drug name or dose can harm a patient, so a clinician must check every word.
3. Q: Why do the eval script and the demo share the same input checks?
   A: So the numbers we report are measured on exactly what the demo would do with the same audio.

## What is NOT tested yet
- The real model ran once (1 Dec, Colab, whisper-small, one self-recorded clinical note): WER 0.256 (10/39) with ADR-3 rules;
  numbers right but "three days" heard as "few days". See evidence/m3-whisper-small-colab-run1.txt. Only ONE clip and ONE speaker,
  so this proves the pipeline works, not how good the model is. The automated tests still use a fake pipeline.
- Formats were tested with tones made by ffmpeg (MP3, OGG, FLAC, M4A, WEBM), not with a real iPhone or WhatsApp
  voice note, and not on Windows. AMR (old Android recorders) should work through ffmpeg but has no test.
- How long whisper-small takes on a 41-minute recording in Colab (GPU or CPU) has not been measured yet.
- Microphone recording was not tried (upload only, in a headless browser).
- Speed on CPU and memory use of whisper-small are unknown (ADR-1 "not verified").
- No deployment (C3).

## Sources used
- openai/whisper-small model card (30 s window, sizes) and Olatunji et al. (2023) Table 4, via ADR-1 (Perfect).
- Gradio docs (Audio component) are listed in the reading list but were not opened for this change; the page was checked by running it with gradio 6.31.0.
