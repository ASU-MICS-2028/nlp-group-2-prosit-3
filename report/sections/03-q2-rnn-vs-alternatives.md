# 3. Are RNNs the best approach? (Q2)

Owner: Opei. Budget: about 1.5 pages. Status: skeleton (no content yet). Write in your own words.
Q2 promises "citations AND our own measurement" (knowledge/understanding.md).

## 3.1 The alternatives
- TBD: transformer encoder-decoder (Whisper), pretrained CTC (wav2vec2), RNN/CTC from scratch. Cite each.

## 3.2 Advantages and disadvantages for Ayamra
- TBD: comparison table (data needed, compute, accuracy on accented speech, clinical words, cost).
- Argument to use: domain shift; benchmark scores do not transfer (AfriSpeech-200 Table 4; learnings/models.md).
  Paper numbers are literature, not our results. Check Table 4 in the PDF before citing.

## 3.3 Our own measurement
- TBD: RNN/CTC vs whisper-small on the SAME subset, split and WER code (task S1).
  Slot: RNN WER = TBD (log row TBD); whisper-small WER = TBD (log row TBD).

## Evidence this section needs
- S1 rows in experiments/log.md (both models, hardware and seed noted)
