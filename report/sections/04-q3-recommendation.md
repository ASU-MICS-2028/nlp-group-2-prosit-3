# 4. Our recommendation and why (Q3)

Owner: Elise. Budget: about 1 page. Status: full draft written by Elise 2026-12-05 (AI-assisted review, see docs/ai-tools-usage.md). Before PDF: re-check Table 4 numbers in the paper PDF (ADR-1 read it via a cut-off web fetch). Write in your own words.

## 4.1 Recommendation
We recommend that Ayamra build its dictation system on a pre-trained Whisper transformer rather than an RNN.
Whisper is more suitable for recognising accented clinical speech when little labelled training data is
available, because it has already learned from a very large amount of varied speech. The system should produce a
draft note, and a clinician should review and correct it before it is saved to the patient's record.

## 4.2 Why (each reason tied to evidence or a citation)

**No labelled hospital data is needed to start.** Whisper can be used to start without any training on Ayamra's
own data. In our tests, we used whisper-small zero-shot, and it still reached a WER of 0.3065 on our 20 clinical
Setswana clips (evidence/s1-whisper-small-d1.summary.txt). An RNN, in contrast, must be trained from scratch
using labelled clips; even our small test model is set to train on about 6 hours of transcribed audio (ADR-5;
evidence/adr5-train-check.txt). For Ayamra, this means doctors or other medical staff would have to spend time
transcribing recordings to create training data, which can be costly and time-consuming.

**Accurate enough for a draft, not for a final record.** On our test clips, whisper-small made about one error
for every three words in the reference transcript (WER 0.3065; 99 errors for 323 words). However, at least 29 of
the 99 errors (about 30%) are not mishearings: speakers say "full stop" aloud, and some reference transcripts
contain glued words such as "Ifneeded" (evidence/s1-whisper-small-d1.sensitivity.txt). Other errors change the
clinical meaning, for example "suppository" became "supervisory" (evidence/s1-whisper-small-d1.csv), and they
read fluently, so a busy reader might not notice them. This is why we recommend Whisper as a tool that produces a
draft note, not a final medical record, and why a clinician must review and correct every transcript before it is
saved.

**Pre-training on varied speech copes with accents.** Models that are pre-trained on large and varied speech cope
much better with African accents. In the AfriSpeech-200 study, whisper-small had a WER of 0.391 on the AfriSpeech
test set (general and clinical speech), against 0.717 for wav2vec2-large-960h, even though wav2vec2 was better on
American audiobooks (0.062 vs 0.167) (Olatunji et al., 2023, Table 4). Both are transformers, so the difference
comes from the training data, not from the architecture. Whisper is such a pre-trained model, and it is a
transformer (whisper-small model card), which is why we recommend it for Ayamra's dictation system.

**Runs without special hardware.** Whisper-small transcribed 239 seconds of audio in 43.9 seconds on a laptop
CPU (Apple M4), without a GPU and with the model already downloaded (evidence/s1-whisper-small-d1.log.txt). This
suggests that a hospital would not need a dedicated GPU to run it, although we did not test long dictations.

## 4.3 What Ayamra would need, and what would change our mind

**What Ayamra would need:**

- **A dictation layer to convert spoken punctuation into symbols:** this would reduce errors caused by phrases
  such as "full stop", which accounted for at least 10 of our 99 errors
  (evidence/s1-whisper-small-d1.sensitivity.txt).
- **Fine-tuning using consented recordings from Ayamra's doctors:** this could help Whisper adapt to the doctors'
  accents and clinical vocabulary beyond its zero-shot performance.
- **A test set checked for duplicates against the training data:** we found that 73 of the 3,227 clips in the dev
  split also appear in the training split (evidence/dev-train-duplicates.txt), which could affect the reliability
  of evaluation.
- **A larger test set covering more accents and speakers:** our current evaluation used only 20 clips, one accent
  and four speakers, which limits how confidently we can generalise the results.

**What would change our mind:** we would reconsider our recommendation if an RNN achieved a lower WER than Whisper
on a larger, independently checked test set, or if Ayamra needed live, word-by-word transcription on small
devices, a requirement we did not test.

## Notes (not part of the report text)
- Before PDF: re-check Olatunji et al. (2023) Table 4 numbers in the paper PDF (ADR-1 read it via a cut-off web fetch).
- "a very large amount of varied speech" (4.1) is kept vague on purpose: the "680,000 hours" figure is [CHECK].
- RNNs for streaming on small devices (He et al., 2019): unread; restore that claim only after reading it.
- evidence/dev-train-duplicates.txt is on PR #26; merge #26 before this section goes into the PDF.
- When the S1 RNN row exists, add one sentence to R1 or 4.3 with the measured RNN WER (same 20 clips).
