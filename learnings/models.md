# Learnings: models

Owner: Perfect   Backup: Elise

## What was done
- **ADR-1 draft (M0):** proposed `openai/whisper-small` zero-shot as the main model, whisper-base/tiny as fallback,
  and our own small RNN (LSTM) + CTC as the contrast model for S1. See `docs/decisions.md`.
- Evidence behind it: Table 4 of the AfriSpeech-200 paper (Olatunji et al., 2023) and two model cards.
  No model has been run by us yet.

## Key insight: a benchmark score only holds on data like the benchmark (domain shift)
The model is not broken; the *score* does not transfer. From AfriSpeech-200 Table 4 (Olatunji et al., 2023):

| Model | LibriSpeech clean WER | AfriSpeech test WER (both domains) |
|---|---|---|
| wav2vec2-large-960h | 0.062 | 0.717 |
| whisper-small | 0.167 | 0.391 |

- wav2vec2-large-960h was trained on read American-English audiobooks (LibriSpeech): best there, worst on African
  accented speech. whisper-small, trained on far more varied audio, also gets worse but much less.
- Every model in that table scores worse on clinical than on general speech.
- For Ayamra: do not choose a model by its published score. Test it on recordings like your doctors' speech
  (accents + clinical words). That is why M2 measures WER on real AfriSpeech clips.
- Report use: Q2 (pros/cons of approaches) and Q3 (recommendation). These are paper numbers, not ours.

## M2: first real transcription (runs m2-pilot-1 and m2-pilot-2, 2026-12-01)
- Code: `src/models/transcribe.py` finds a clip by `audio_id` in one parquet file of evie-8/afrispeech-200,
  downloads only the row group that holds it (not the 500 MB file), resamples to 16 kHz, runs the model through the
  team's shared adapter (`src/demo/whisper_model.py`) and writes a CSV for `evaluation.wer`.
  Tests: `tests/test_transcribe.py` (no downloads).
- Result: reference `rickets in growing children 2.` vs hypothesis `Rickets in growing children too, full stop.`
  → WER 3/5 = 0.60 (1 S: 2→too; 2 I: full, stop). Reproduced exactly with the team's pinned versions.
- Lesson: every clinical word was right; the errors are dictation habits (number spoken as a word, punctuation
  spoken aloud). Opei's self-recorded run (m3-colab-1) hit the same number-format issue. Doctors dictate like this,
  so Ayamra's system needs a rule for spoken punctuation and numbers (link to ADR-3 "gave up: number rules").
- Speed: 14 s on the laptop CPU to load the cached model and transcribe a 4 s clip. Fetching the clip over the
  network took 102 s; the first run also downloaded the 927 MB model.
- Limits: one 4-second clip = workflow check, not performance.

## S1 step 1: whisper-small on the 20 D1 clips (run s1-whisper-d1, 2026-12-01)
- Command: `PYTHONPATH=src .venv/bin/python -m evaluation.run_eval data/d1/manifest.csv --model openai/whisper-small --out evidence/s1-whisper-small-d1`
- Headline: **WER 0.3065** (99 errors / 323 words), 0 clips failed, 44 s on an Apple M4 CPU.
- Three kinds of error, seen clip by clip:
  1. Spoken punctuation written as words ("comma", "Full stop."); the worst clip (WER 1.04) is full of "comma".
  2. Reference artefacts: the model writes "If needed", the reference says "Ifneeded" (scored as 2 errors).
  3. Real clinical errors: suppository → supervisory, loop diuretic → lube diuretic, metastases → matters.
- Diagnostic only (experiments/s1_sensitivity.py): 0.2755 without the 6 spoken punctuation words; 0.2090 if we also
  un-glue 14 reference artefacts. About a third of the errors are not hearing errors. Headline stays 0.3065 until ADR-3.
- Context, not comparison: the AfriSpeech paper reports 0.372 for whisper-small on clinical dev (different subset).

## S1 step 2: our own RNN/CTC, code (2026-12-04, not yet trained)
- `src/models/rnn_ctc.py`: 80 log-mel features -> convolution (halves time steps) -> 3 bidirectional LSTM layers
  (256 units) -> per-step character scores -> greedy CTC decoding. 4,329,255 parameters.
- `src/models/train_rnn.py`: takes random blocks of `train`, excludes test ids and test transcripts, saves a
  checkpoint every epoch and resumes after a disconnect. Notebook: `notebooks/s1_rnn_colab.ipynb`.
- Scored with the same runner as Whisper: `--model rnn:<checkpoint>`.
- Tested: `tests/test_rnn_ctc.py` (suite: 85 passed, 1 skipped) and a tiny real-data run (evidence/s1-rnn-smoke.txt).
- What went wrong: the first real-data run died on a network timeout, so downloads now retry.
- NOT tested: GPU, the Colab notebook, a full training run, the RNN on the 20 test clips.

## S1 result: our RNN versus Whisper (run s1-rnn-d1, 2026-12-05)
- Our RNN: **WER 1.0217**; whisper-small: **0.3065**; same 20 clips and WER code.
- RNN training: 1,900 clips, 30 epochs, 7.3 min of epochs on a Tesla T4. Train loss 3.91 -> 0.97; validation WER
  stayed near 1 (best 0.9435).
- Safe claim: "our small RNN, trained briefly from scratch on about 5 hours, produced no usable transcript".
  Unsafe claim: "RNNs cannot do this".
- Not tested: more epochs or data, tuning, other seeds, a language model, same-accent training data.

## How to check it
- Open the AfriSpeech-200 paper (arXiv 2310.00274), Table 4, and compare the numbers quoted in ADR-1.
- Open the whisper-small model card and find the size table and the "up to 30s" sentence.

## Glossary (every technical term in one line)
- Zero-shot: using a pretrained model as-is, with no training on our data.
- Fine-tuning: continuing a pretrained model's training on a small set of our own labelled data.
- Pretrained model: a model already trained by someone else on large data, which we download and use.
- Parameters: the numbers a model learns; more parameters usually means more memory and slower runs.
- Encoder-decoder (sequence-to-sequence): one network reads the audio, a second writes the text word by word (Whisper).
- CTC head: a final layer that outputs one symbol per audio moment, then merges repeats and blanks (wav2vec2, our RNN).
- Domain shift: a model trained on one kind of audio (e.g. US audiobooks) doing worse on another (e.g. African accents).
- LibriSpeech: a corpus of read English audiobooks, the usual ASR benchmark.
- RNN (recurrent neural network): reads a sequence one step at a time, carrying a summary (hidden state) forward.
- Hidden state: the RNN's running memory; updated every step from the new input and the previous state.
- Vanishing gradient: the training signal shrinks as it is multiplied back through many steps (e.g. 0.8^50 ≈ 0.00001).
- LSTM: an RNN with a memory cell and gates (learned switches) that keep long-range memory from fading.
- Bidirectional RNN: two RNNs, one reading forwards and one backwards, so each moment sees past and future context.
- Blank (CTC): an extra output symbol meaning "no new letter here"; lets CTC write double letters like "ll".

## Viva practice
Viva practice: pending

## Sources used
- Olatunji et al. (2023), AfriSpeech-200, TACL, Table 4.
- openai/whisper-small and facebook/wav2vec2-base-960h model cards (read 2026-12-01).
