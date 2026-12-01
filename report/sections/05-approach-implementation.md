# 5. Approach and implementation (Q4)

Owners: Elise (data), Perfect (models), Nana/Opei (demo). Budget: about 2 pages. Status: skeleton (no content yet).

## 5.1 Data
- TBD: AfriSpeech-200 subset (size, accents, split, seed) from ADR-2 and D1. Dataset stats come from the dataset card,
  with source and date (TBD).

## 5.2 Models
- TBD: whisper-small zero-shot (ADR-1); our LSTM + CTC (S1); fine-tuning only if C2 is reached.

## 5.3 Evaluation method
- TBD: WER definition and text normalisation (ADR-3); number-format decision still open.

## 5.4 Demo (audio in, text out)
- TBD: Gradio page, input checks, DRAFT warning (ADR-4, M3). Screenshot: evidence/m3-demo-stub-screenshot.png or
  evidence/m3-demo-whisper-small-colab.png.

## Evidence this section needs
- D1 manifest script; M3 test output (evidence/m3-demo-pytest.txt)
