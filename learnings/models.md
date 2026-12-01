# Learnings: models

Owner: Perfect   Backup: Elise

## What was done
- **ADR-1 draft (M0):** proposed `openai/whisper-small` zero-shot as the main model, whisper-base/tiny as fallback,
  and our own small RNN (LSTM) + CTC as the contrast model for S1. See `docs/decisions.md`.
- Evidence behind it: Table 4 of the AfriSpeech-200 paper (Olatunji et al., 2023) and two model cards.
  No model has been run by us yet.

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

## Viva practice
Viva practice: pending

## Sources used
- Olatunji et al. (2023), AfriSpeech-200, TACL, Table 4.
- openai/whisper-small and facebook/wav2vec2-base-960h model cards (read 2026-12-01).
