# Full report draft (one technical report: Section A + Section B)

Status: AI draft (Claude Code, 2026-12-04) for the report compiler, checked by: nobody yet.
Built from: the compiler's PDF draft (Section A argument and references), report/sections/02-q1-rnns.md (Perfect),
docs/decisions.md, experiments/log.md, evidence/, learnings/, report/integrator-checks.md.
Rules: every number below has a file in evidence/ or a row in experiments/log.md, or is a literature number with a
citation. Anything marked **[TBD]** or **[CHECK]** must be resolved before the PDF. The "Compiler notes" at the end
are NOT part of the report.

---

# Recurrent Neural Networks or Transformers? Building and Testing a Dictation System for Ayamra's Doctors

Perfect, Opei, Elise, Nana (Group 2, ICS554 Natural Language Processing, Ashesi University)

Code, data selection and every result: **https://github.com/ASU-MICS-2028/nlp-group-2-prosit-3**

## Abstract

Ayamra, a network of hospitals in African cities, wants doctors to dictate clinical notes instead of writing
them. A consultant advised building the system with recurrent neural networks (RNNs). This report answers
Ayamra's four questions in two sections. Section A explains what RNNs are and how they recognise speech (Q1),
compares them with the alternatives (Q2) and gives our recommendation (Q3). Section B answers whether we can
build that recommendation (Q4) by describing what we built and measured. We argue that RNNs, especially LSTMs
trained with connectionist temporal classification (CTC), are a sound design but no longer the best one:
pre-trained transformers lead on published benchmarks and train in parallel, and models pre-trained on large,
varied audio lose much less accuracy on African-accented speech. We recommend a pre-trained transformer
encoder-decoder (Whisper), run inside the hospital, with fine-tuning on Ayamra's own speech as the next step to
test. **[CHECK: Q3 owner (Elise) confirms this recommendation.]** To test
this, we built a dictation demo with input checks and a mandatory clinician-review warning. We also measured
whisper-small, zero-shot, on 20 clinical Setswana-accented clips from AfriSpeech-200: word error rate (WER)
0.3065. Roughly 30% of those errors (29 of 99) come from spoken punctuation and transcript artefacts, not from
mishearing speech. The rest include dangerous clinical errors (for example "metastases" heard as "matters"), so every
transcript must be checked by a clinician. On the same clips, our own small RNN (BiLSTM with CTC), trained from scratch on 1,900 clips,
reached WER 1.0217: it produced no usable transcript.

## 1 Introduction

Ayamra reports that its doctors spend a large part of their time writing notes. Speaking is faster than writing,
so Ayamra asked for a
system that turns a doctor's dictation into text. In speech-recognition terms this is large-vocabulary,
continuous, speaker-independent automatic speech recognition (ASR) (Jurafsky and Martin, 2025, ch. 16), with
three extra difficulties: African-accented English, clinical vocabulary (drug names, anatomy), and the habits of
dictation, such as saying "full stop" or "comma" out loud.

Ayamra asked four questions:
**Q1** What are RNNs, and how can they solve this problem?
**Q2** Are RNNs the best approach, and what are their advantages and disadvantages against the alternatives?
**Q3** Would we recommend building with RNNs? If not, what instead, and why?
**Q4** Could we follow our recommendation and build a system that solves the problem?

Section A answers Q1–Q3 from the literature (§A.1–A.4). Section B answers Q4 with our own implementation and
measurements (§B.1–B.6) and ends with limitations and ethical considerations (§B.7–B.8), following ACL practice.
Throughout, we judge each approach against five requirements for Ayamra: (i) low WER on accented clinical
English; (ii) robustness to accents and recording conditions; (iii) usable text output (punctuation, numbers);
(iv) acceptable speed on ordinary hospital hardware; and (v) patient privacy. Our own measurements are small:
20 clips, one accent label, clinical speech only and four speaker IDs, so they describe those clips, not African
accents in general (§B.7).

---

# Section A: Recurrent Neural Networks and Speech Recognition

## A.1 What are recurrent neural networks? (Q1)

**The simple RNN.** Speech is a sequence: what a doctor says now depends on what came just before. A recurrent
neural network reads a sequence one step at a time and keeps a running summary of what it has seen, called the
hidden state (Elman, 1990; Jurafsky and Martin, 2025, ch. 8). At step $t$, with input $x_t$ and previous state
$h_{t-1}$:

$$h_t = \tanh(W_x x_t + W_h h_{t-1} + b) \qquad (1)$$

The same weights are reused at every step, so an RNN can read inputs of any length. Training "unrolls" the
network over the sequence and applies backpropagation through time (Werbos, 1990).

*Worked example.* With one number per step, $W_x = 0.5$, $W_h = 0.8$, $b = 0$, $h_0 = 0$ and inputs
$x = (1, 0, 0)$ (a sound, then silence): $h_1 = \tanh(0.5) = 0.462$, $h_2 = \tanh(0.8 \times 0.462) = 0.354$,
$h_3 = \tanh(0.8 \times 0.354) = 0.276$. The network still "remembers" the sound at step 3, but the memory fades
at every step.

**The memory problem and the LSTM.** That fading is the main weakness of plain RNNs. During training the error
signal travels backwards through every step and is multiplied by a similar factor each time; if the factor is
below 1 it shrinks towards zero (the *vanishing gradient*). For example $0.8^{50} \approx 0.00001$. Bengio et al.
(1994) showed that gradient-based learning gets harder as dependencies get longer. The long short-term memory
network (LSTM; Hochreiter and Schmidhuber, 1997) adds a memory cell $c_t$ controlled by learned *forget*, *input*
and *output* gates:

$$c_t = f_t \odot c_{t-1} + i_t \odot g_t, \qquad h_t = o_t \odot \tanh(c_t) \qquad (2)$$

Because the cell is updated by addition, the error signal can survive across many steps. *Bidirectional* RNNs
run one network forwards and one backwards and join their states, so each moment "sees" both what came before
and after (Schuster and Paliwal, 1997). By the mid-2010s, stacked bidirectional LSTMs were the default neural
model for sequences in language and speech (Jurafsky and Martin, 2025, ch. 8).

## A.2 How RNNs recognise speech (Q1)

**The problem.** A recording is first turned into a log-mel spectrogram: short frames (about 25 ms, every 10 ms),
each described by about 80 frequency bands (Jurafsky and Martin, 2025, §16.2). One second of speech becomes about
100 frames but contains only two or three words, so the core difficulty is *alignment*: which frames belong to
which letters?

**RNN encoders with CTC.** Connectionist temporal classification (CTC; Graves et al., 2006) lets a bidirectional
LSTM output, for every frame, a probability for each letter plus a special *blank*. Training adds up every
frame-to-letter alignment that collapses to the correct text; at prediction time repeats are merged and blanks
removed, so `h h e - l l - l o o` becomes `hello`. No pronunciation dictionary and no frame labels are needed.
Graves et al. (2013) trained deep bidirectional LSTMs end to end and reached 17.7% phoneme error on TIMIT, the
best reported at the time (with an RNN transducer and pre-training, on read American English). Deep Speech
(Hannun et al., 2014) and Deep Speech 2 (Amodei et al., 2016) scaled RNN-CTC to large English and Mandarin
datasets. CTC's main weakness is that it assumes the letters are independent of each other given the audio, so
fluent text usually needs a separate language model (Jurafsky and Martin, 2025, §16.4).

**Other RNN designs.** Encoder-decoders with attention, such as Listen, Attend and Spell (Chan et al., 2016),
let an LSTM "speller" write characters while attending to an LSTM "listener"; the speller acts as a built-in
language model. The RNN transducer (Graves, 2012) emits text while audio arrives and underlies streaming
recognisers on phones (He et al., 2019).

**Applied to Ayamra.** An RNN system for Ayamra would convert each dictation to log-mel features, pass them
through stacked bidirectional LSTMs, decode with CTC, and be scored by word error rate:

$$\text{WER} = \frac{S + D + I}{N} \qquad (3)$$

where $S$, $D$ and $I$ are the word substitutions, deletions and insertions needed to turn the system's output
into the reference, and $N$ is the number of reference words. *Example from our own results (§B.6):* 46
substitutions, 1 deletion and 52 insertions against 323 reference words give $(46+1+52)/323 = 0.3065$. So the
answer to Q1 is yes: RNNs give a complete, well-understood way to build the system. We implemented a small
version of this pipeline (§B.3); it was trained on other clips and tested on the
same 20 clips (§B.6).

## A.3 Are RNNs the best approach? (Q2)

**The alternatives.** *Transformers* (Vaswani et al., 2017) replace recurrence with self-attention: every position
looks at every other position in one step. This removes the two RNN weaknesses that Vaswani et al. name: the
sequential computation that "precludes parallelization within training examples", and the long path that
information must travel between distant positions. The same CTC and encoder-decoder frameworks work with
transformer layers; the Conformer adds convolution for local sound patterns (Gulati et al., 2020). Most
importantly for Ayamra, transformers scale to very large *pre-trained* speech models. wav2vec 2.0 learns from
unlabelled audio and is then fine-tuned with a CTC head (Baevski et al., 2020). Whisper is a transformer
encoder-decoder trained on 680,000 hours of web audio and writes punctuated, cased text directly (Radford et al.,
2023).

**Evidence from benchmarks.** In a controlled comparison with the same toolkit and data, transformers beat RNNs
on 13 of 15 ASR benchmarks (Karita et al., 2019). Table 1 shows published LibriSpeech results.

| System (family) | test-clean | test-other | Source |
|---|---|---|---|
| Deep Speech 2 (RNN, CTC) | 5.3 | 13.3 | Amodei et al. (2016) |
| LAS + SpecAugment (RNN) | 2.5 | 5.8 | Park et al. (2019) |
| Conformer-L (transformer) | 1.9 | 3.9 | Gulati et al. (2020) |
| wav2vec 2.0 Large (transformer) | 1.8 | 3.3 | Baevski et al. (2020) |
| Whisper large-v2, zero-shot (transformer) | 2.7 | 5.2 | Radford et al. (2023) |

*Table 1: Published WER (%) on LibriSpeech (read audiobooks). Literature numbers, not ours; different training
setups, so trends only.* **[CHECK each number against its paper before submission.]**

**Benchmarks do not transfer: the African-accent evidence.** LibriSpeech is read American-English audiobooks;
Ayamra's doctors speak accented clinical English. The AfriSpeech-200 paper (Olatunji et al., 2023, Table 4)
shows how much this matters (Table 2): wav2vec2-large-960h is far better than whisper-small on LibriSpeech but
far worse on African-accented speech, and every model does worse on clinical than general speech.

| Model (zero-shot) | LibriSpeech clean | AfriSpeech general | AfriSpeech clinical | AfriSpeech both |
|---|---|---|---|---|
| wav2vec2-large-960h | 0.062 | 0.641 | 0.797 | 0.717 |
| whisper-small (244M parameters) | 0.167 | 0.330 | 0.455 | 0.391 |

*Table 2: WER from Olatunji et al. (2023), Table 4, AfriSpeech test split (literature numbers, as quoted in our
ADR-1).* This is *domain shift*: a model trained on narrow data loses accuracy on speech unlike its training data.
Robustness also comes from data scale: Radford et al. (2023) report that Whisper makes far fewer errors than a
LibriSpeech-only model of equal LibriSpeech accuracy across a dozen out-of-domain test sets (about 55% fewer on
average). Commercial ASR has also shown large error gaps between speaker groups (Koenecke et al., 2020).

**Advantages and disadvantages.** Table 3 weighs the two families against Ayamra's requirements.

| Criterion | RNN (LSTM/GRU with CTC, LAS or RNN-T) | Pre-trained transformer (Whisper, wav2vec 2.0) |
|---|---|---|
| Accuracy | Strong with large labelled data; behind transformers on most benchmarks (Karita et al., 2019) | State of the art (Table 1) |
| Accents | Only the accents in its training data | Pre-trained on large, varied audio; whisper-small loses far less than LibriSpeech-only wav2vec2 on African accents (Table 2) |
| Data Ayamra must label | Hundreds to thousands of hours to train from scratch | Usable zero-shot; fine-tune with far less |
| Training | Sequential in time; hard to parallelise (Vaswani et al., 2017) | Parallel; scales to very large corpora |
| Output text | Bare letters; punctuation and casing need extra models | Whisper writes punctuation and casing |
| Streaming / small devices | Natural, constant memory per step (He et al., 2019) | Needs chunking; attention cost grows with length squared |
| Ecosystem | Few maintained pre-trained RNN recognisers | Many open models and tools |

*Table 3: Advantages and disadvantages for Ayamra.*

RNNs keep two real advantages: constant cost per step (good for always-on streaming on small devices) and
conceptual simplicity. For Ayamra, the disadvantages weigh more. The biggest is data: accented, clinical,
labelled speech is scarce; Olatunji et al. (2023) describe speech data as "non-existent for the majority of
African accents". An RNN trained from scratch must learn all of speech from such data, while a pre-trained
transformer starts from hundreds of thousands of hours. **Our answer to Q2 is no:** RNNs are a valid approach,
but not the best one for this problem. Section B tests this claim with our own models on the same clips.

## A.4 Our recommendation (Q3)

<!-- Written by Elise (Q3 owner), 2026-12-05; source: report/sections/04-q3-recommendation.md (edit there first). -->

We recommend that Ayamra build its dictation system on a pre-trained Whisper transformer rather than an RNN.
Whisper is more suitable for recognising accented clinical speech when little labelled training data is
available, because it has already learned from a very large amount of varied speech. The system should produce a
draft note, and a clinician should review and correct it before it is saved to the patient's record.

**Why.**

**No labelled hospital data is needed to start.** Whisper can be used to start without any training on Ayamra's
own data. In our tests, we used whisper-small zero-shot, and it still reached a WER of 0.3065 on our 20 clinical
Setswana clips (evidence/s1-whisper-small-d1.summary.txt). An RNN, in contrast, must be trained from scratch
using labelled clips; even our small test model was trained on about 5 hours of transcribed audio (2,000 clips;
evidence/s1-rnn-d1.data-summary.txt). For Ayamra, this means doctors or other medical staff would have to spend
time transcribing recordings to create training data, which can be costly and time-consuming. On the same 20
clips, whisper-small reached a WER of 0.3065 zero-shot, while our small RNN, trained with our limited data and
budget, reached a WER of 1.0217, correctly transcribing only 23 of the 323 reference words (experiments/log.md,
run s1-rnn-d1). This supports Whisper as the stronger starting point: it needed no labelled data, while our small
RNN, trained from scratch on about 5 hours, produced no usable transcript.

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

---

# Section B: Implementation and Results

Section B answers **Q4**: can we follow the recommendation? We built the pieces a hospital pilot would need, at
small scale and on free compute: a reproducible test set (§B.2), the recommended model and the consultant's RNN
(§B.3), a dictation demo with safety checks (§B.4), and our own tested scoring code (§B.5). §B.6 reports what we
measured. All code, the clip selection, logs and raw outputs are in the repository linked on page 1.

## B.1 Approach and architecture

We followed one rule for fairness: **every model is scored on the same clips, with the same split, the same text
normalisation and the same WER code**, and every run is logged with its hardware, seed and raw output
(experiments/log.md). We use free tiers only: a laptop CPU and Google Colab. Choices are recorded as short decision
records (docs/decisions.md, ADR-1 to ADR-5).

**Architecture.** Figure 1 shows the system. Its central design choice is a single *model slot* with one
interface, `(audio samples, sample rate) → text`. Any recogniser that fits this slot (a stub, whisper-small, our
RNN, or later a fine-tuned model) is used unchanged by both paths that need it:

- the **dictation path** (top), which a doctor uses through the web page; and
- the **evaluation path** (bottom), which scores a model on the fixed test clips.

Both paths pass audio through the **same input checks** before the model. A score measured on the evaluation path
is therefore a score for exactly what the dictation path would do with the same audio.

![Figure 1: system architecture](figures/fig1_architecture.png)

*Figure 1: Architecture of our system. The demo and the evaluation runner share the input checks and the model
slot, so every model is tested exactly as it would run for a doctor. Everything runs on our own machine or
Colab; no audio is sent to an outside service.*

**Inside the model slot.** Figure 2 contrasts the two recognisers we compare. Both start from the same 16 kHz
audio; they differ in how much they already know before seeing our data.

![Figure 2: the two recognisers in the model slot](figures/fig2_models.png)

*Figure 2: The two models in the slot. Whisper brings pre-trained knowledge and its decoder acts as a language
model; our RNN must learn everything from our small training set and has no language model (§A.2).*

## B.2 Data

We used AfriSpeech-200 (Olatunji et al., 2023), the pan-African accented English dataset named in Ayamra's brief,
from the Hugging Face copy `evie-8/afrispeech-200`.

- **Test set (D1).** From the `dev` split (3,227 clips), we kept the 146 clips labelled *clinical* and *Setswana*
  accent, and picked 20 with a fixed random seed (42) (ADR-2). The 20 clips hold 323 reference words and 239 s of
  audio; the longest is 26 s, under Whisper's 30 s window (evidence/d1-manifest-build.txt,
  report/integrator-checks.md). The script reads only the text columns of the dataset files and saves only the 20
  clips, so the full dataset is never downloaded (src/manifest/make_manifest.py).
- **Independent check.** A second team member wrote a separate selection script from the written rule alone; it
  picked the same 20 clips in the same order (evidence/d1-independent-check.txt).
- **What the test set really is.** The 20 clips come from only 4 speakers (9, 5, 3 and 3 clips), labelled South
  Africa and Botswana. At least 8 of the 20 reference transcripts contain text-extraction artefacts: words glued
  together ("Ifneeded", "loopdiuretic"), and one reference is junk text ("Com pdf products 1302946g.")
  (evidence/d1-manifest-build.txt). We did not edit the references. We kept the junk clip: listening to it confirms the speaker
  reads that text aloud, and removing a clip after seeing the scores would risk choosing results (ADR-6).
- **Pilot clip.** The pilot clip used for the first workflow test (M2) is excluded from the test set.
- **Training data for the RNN.** Clips from the separate `train` split (57,819 clips) (ADR-5). The splits are
  not perfectly separate: one test clip id also appears in `train`, though none of the 4 test speakers does
  (evidence/adr5-train-check.txt). The training code therefore refuses any clip whose id or transcript matches a
  test clip (src/models/train_rnn.py). The final run used 2,000 clips (5.06 h): 1,900 for training and
  100 held out for validation; 1,205 clinical and 795 general; the largest accent groups were Yoruba (660), Hausa
  (230), Swahili (200), Ijaw (145), isiZulu (139) and Afrikaans (100). They came from random blocks of the split,
  skipping 212 clips in those blocks for length (evidence/s1-rnn-d1.data-summary.txt). The training accent mix
  therefore differs from the all-Setswana test set.
- **Same recordings in both splits.** During our investigation we found that 73 of the 3,227 clips in the `dev`
  split also appear in the `train` split. Although in `train` they have a different speaker label and, in 69
  cases, a different accent label, we discovered they are the same recordings. This was confirmed by comparing
  their file path, transcript and duration (evidence/dev-train-duplicates.txt); for the one in our test set, the
  audio bytes are identical. This means that a check that only compares speaker labels could miss these
  duplicates. One of our 20 test clips is among them. The RNN's training code excludes any clip whose id or
  transcript matches a test clip (src/models/train_rnn.py), and whisper-small was not trained on this data, so
  neither model's result on our 20 clips is affected by these duplicates.

## B.3 Models

1. **whisper-small, zero-shot** (ADR-1): the recommended model family, used as downloaded, with no training on
   our data; English transcription, audio cut into 30 s chunks (Figure 2, left). Chosen because it is the smallest Whisper size
   with published AfriSpeech results (Table 2) and fits free compute.
2. **Our own BiLSTM + CTC, trained from scratch** (ADR-5): the consultant's approach in miniature. 80-band log-mel
   features at 16 kHz, bidirectional LSTM layers, and a CTC output over characters plus blank; 4.33 million
   parameters (Figure 2, right; src/models/rnn_ctc.py, src/models/train_rnn.py). A pipeline smoke test on 8 clips ran end to end
   (evidence/s1-rnn-smoke.txt); that test is a workflow check, not a result. Final run: 30 epochs, batch 16, learning rate 3e-4, seed 42, on a Colab Tesla T4;
   the epochs took 7.3 minutes in total, excluding data download (evidence/s1-rnn-d1.run-info.txt,
   evidence/s1-rnn-d1.history.csv).

By design this comparison is *a small RNN on our budget* versus *a large pre-trained transformer*. It shows what
Ayamra would get from each path with limited labelled data; it is not a verdict on RNNs in general.

## B.4 The dictation system

The demo (src/demo/) takes a recording and returns a draft note. It has four stages:

1. **Input checks** (audio_checks.py), cheapest first: a file is given and is not empty; it can be read as audio;
   it is no longer than 60 s; it is mixed to mono; it is not silent; and it is resampled to 16 kHz. Fixes are
   reported to the user (for example, 8 kHz phone audio triggers a "lower accuracy" warning), and unusable audio
   stops with a plain message instead of a crash.
2. **The model**, behind one interface, `(samples, sample rate) → text`. A stub model and whisper-small plug into
   the same slot, so a fine-tuned model can replace the base model by changing one setting.
3. **Output checks.** An empty transcript, a model crash or running out of memory all return a message, never a
   crash, and every transcript is labelled *DRAFT: a clinician must check it*.
4. **A Gradio web page** (ADR-4): upload or record, press Transcribe, read the draft and the input-check notes.

The same input checks are used by the evaluation runner, so the scores in §B.6 are measured on exactly what the
demo would do with the same audio. 51 automated tests pass (1 skipped) for the checks, pipeline, page, model
adapter and evaluation runner (evidence/m3-demo-pytest.txt). The page was run with whisper-small on Colab on one
self-recorded clip (evidence/m3-demo-whisper-small-colab.png).

## B.5 Evaluation method

We wrote our own WER code (src/evaluation/wer.py, ADR-3) so that every step can be explained. It computes the
word-level edit distance and **corpus WER**: total errors over total reference words, so short clips do not
dominate. Reference and hypothesis are normalised the same way: Unicode NFC, lower case, every character other
than letters, digits, apostrophes and spaces becomes a space. Numbers are **not** converted between digits and
words. The code passes hand-worked tests and agrees with the `jiwer` library on 2,000 random sentence pairs with
0 differences (evidence/e1-wer-pytest.txt). We report a breakdown by accent and domain with the same code
(src/evaluation/report.py).

## B.6 Results

| Run | Model | Test data | WER | Hardware | Log row |
|---|---|---|---|---|---|
| s1-whisper-d1 | whisper-small, zero-shot | 20 clinical Setswana clips (D1) | **0.3065** (99/323: S 46, D 1, I 52) | Apple M4 laptop, CPU | s1-whisper-d1 |
| s1-rnn-d1 | our BiLSTM + CTC, from scratch | same 20 clips | **1.0217** (330/323: S 272, D 28, I 30) | Colab Tesla T4 GPU | s1-rnn-d1 |

*Table 4: Main result. Same clips, normalisation and WER code for both rows. Run times are not comparable
across hardware.*

**whisper-small.** On the 20 clips, whisper-small reached WER 0.3065; no clip failed the input checks
(evidence/s1-whisper-small-d1.summary.txt). It transcribed the 239 s of audio in 43.9 s on a laptop CPU with the
model already downloaded, about 0.18 × real time (evidence/s1-whisper-small-d1.log.txt), so speed on ordinary
hardware is not a barrier for dictation of this length.

**One clip moves the number a lot.** Errors per clip range from 0 to 24; the worst clip alone holds 24 of the 99
errors (24 errors on 23 reference words): "cervix and adnexa shows enlarged ovarian mass" came out as "the nexus
is used in large variant methods", with spoken "comma" and "underscore" on top. Without it, the WER is 0.2500;
the median per-clip WER is 0.2679 (evidence/s1-whisper-small-d1.per-clip.txt). With 20 clips, the headline
number should be read as approximate.

**What the errors are.** Reading every clip, we found three kinds of error:

1. **Dictation habits.** Speakers say punctuation aloud; the reference writes "." and the model writes "full
   stop". Removing only "full stop" and "comma" lowers the WER to 0.2755 (evidence/
   s1-whisper-small-d1.sensitivity.txt). This is a lower bound: the outputs also contain "coma", "hyphen",
   "underscore" and mis-heard forms such as "full stock" (integrator issue 1).
2. **Reference artefacts and conventions.** The model writes "if needed" where the reference has "Ifneeded";
   it also writes US spellings ("tumor" for "tumour") and expands "acute MI" to "acute myocardial infarction".
   These are not mishearings. Also un-gluing 14 reference artefacts gives 0.2090 (diagnostic only, same file).
   Together, these two diagnostics remove 29 of the 99 counted errors (99 → 70), roughly 30%; because the
   punctuation rule is a lower bound, the true share is somewhat higher.
3. **Real clinical errors**, which are the dangerous ones:
   "suppository" → "supervisory"; "metastases develop rarely" → "matters this
   is developed rarely"; "A-V nodal conduction" → "actual ventricular nodal conduction"
   (evidence/s1-whisper-small-d1.csv). Each changes or destroys the clinical meaning, and each reads fluently,
   so a busy reader might not notice it.

The headline stays 0.3065 under our agreed scoring rules; the diagnostics explain it, they do not replace it.

**The RNN.** Our BiLSTM + CTC reached WER 1.0217 on the same 20 clips: only 23 of the 323 reference words came
out right, and the extra words push the rate above 1 (evidence/s1-rnn-d1.summary.txt). The output sometimes
resembles the sound without being the word ("hidose" for "high-dose", "larings" for "larynx"), but no transcript
is usable (evidence/s1-rnn-d1.csv). Its training loss fell from 3.91 to 0.97 over 30 epochs, while WER on the 100
held-out training-split clips stayed near 1 (best 0.9435, epoch 26; evidence/s1-rnn-d1.history.csv): it fitted its
training clips better without learning to transcribe new ones well. The run was short (7.3 minutes of epochs), and
we did not test whether more epochs, more data or tuning would help. This result describes *this small RNN with
this data and training*, not RNNs in general.

**Answer to Q4.** Yes, with conditions. With open tools and free compute we built a working dictation pipeline
around the recommended model, measured it on real accented clinical speech, and found it usable as a draft
generator, not as an unchecked record. For a hospital pilot, Ayamra would still need: fine-tuning on its own
consented dictations, a dictation layer for spoken punctuation and numbers, a larger test set across its
doctors' accents, and secure deployment.

## B.7 Limitations

- **Small, narrow test set.** 20 clips, one accent label (Setswana), clinical only, 4 speakers, about 4 minutes
  of audio. Our results describe these clips, not "African accents" or AfriSpeech as a whole.
- **Not comparable with the paper.** Olatunji et al. (2023) report 0.455 for whisper-small on the clinical *test*
  split; our 0.3065 is on 20 *dev* clips with different normalisation. The two numbers must not be compared.
- **Noisy references.** Glued words and one junk transcript inflate the WER of every model equally.
- **No fine-tuning** of Whisper was done (planned as a next step), so we show the zero-shot starting point only.
- **The RNN comparison is not like for like.** It differs from Whisper in architecture, size, pre-training and
  training data at once, so it cannot isolate the effect of using an RNN. One training run, one seed, no tuning.
- **Not tested:** one team member listened to only four clips (suppository, metastases and the junk text were
  confirmed; "loop" versus "lube" could not be told apart, so we do not count it as a proven model error); noisy wards, phone-quality audio, recordings
  over 60 s and real doctors were not tested; the demo was run with the real model on one self-recorded clip only.
- **Hardware differs** between the two models (laptop CPU versus Colab GPU), so only WER is compared, not speed.

## B.8 Ethical considerations

- **Patient safety.** Fluent but wrong medical words (§B.6) are the main risk. The demo labels every transcript
  as a draft that a clinician must check, and Ayamra's process must keep that step.
- **Privacy.** Voice recordings and clinical notes are sensitive. Our recommendation runs the model inside the
  hospital; our demo has no login or patient-data handling and is not a clinical system (ADR-4). No audio is
  stored in our repository.
- **Fairness.** ASR errors fall unevenly across speaker groups (Koenecke et al., 2020). Ayamra should report WER
  per accent and per gender before launch; our tooling already produces per-group tables.
- **Hallucination.** Whisper can produce fluent text that was not spoken, for example over silence; our silence
  check reduces but does not remove this risk.
- **Data licence.** The original dataset, `intronhealth/afrispeech-200`, is tagged CC BY-NC-SA 4.0; the copy we
  used shows no licence tag (both checked 2026-12-05). We therefore treat the 20 reference transcripts in our
  repository under the original licence: attribution, non-commercial use, share-alike (evidence/DATA-LICENCE.md).
  A commercial deployment by Ayamra should not rely on this data without checking the permission it needs.

## Conclusion

RNNs, and LSTMs with CTC in particular, are a sound way to turn speech into text (Q1), but they are not the best
way for Ayamra today (Q2): pre-trained transformers lead on published benchmarks, train in parallel, and models
pre-trained on large, varied audio lose far less accuracy on African-accented speech. We recommend a pre-trained
Whisper model run inside the hospital, fine-tuned on its doctors' speech once that is tested, followed by a
dictation layer and a mandatory clinician check (Q3). **[CHECK: Q3 owner confirms.]** Our prototype and
measurements show this can be built with open tools on free compute (Q4): whisper-small reached WER 0.3065 on 20
clinical Setswana clips, and its remaining errors show exactly where adaptation and human review are needed.
Our own small RNN, trained from scratch on about 5 hours of audio,
reached WER 1.0217 on the same clips, so with limited labelled data and compute the pre-trained route was far ahead. Next steps: fine-tune on AfriSpeech clinical speech, add spoken-command
rules, and test on a larger set covering more accents.

## References

Dario Amodei et al. 2016. Deep Speech 2: End-to-end speech recognition in English and Mandarin. In *Proceedings of ICML*, pages 173–182.

Alexei Baevski, Yuhao Zhou, Abdelrahman Mohamed, and Michael Auli. 2020. wav2vec 2.0: A framework for self-supervised learning of speech representations. In *Advances in NeurIPS 33*, pages 12449–12460.

Yoshua Bengio, Patrice Simard, and Paolo Frasconi. 1994. Learning long-term dependencies with gradient descent is difficult. *IEEE Transactions on Neural Networks*, 5(2):157–166.

William Chan, Navdeep Jaitly, Quoc Le, and Oriol Vinyals. 2016. Listen, attend and spell: A neural network for large vocabulary conversational speech recognition. In *Proceedings of ICASSP*, pages 4960–4964.

Jeffrey L. Elman. 1990. Finding structure in time. *Cognitive Science*, 14(2):179–211.

Alex Graves. 2012. Sequence transduction with recurrent neural networks. arXiv:1211.3711.

Alex Graves, Santiago Fernández, Faustino Gomez, and Jürgen Schmidhuber. 2006. Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks. In *Proceedings of ICML*, pages 369–376.

Alex Graves, Abdel-rahman Mohamed, and Geoffrey Hinton. 2013. Speech recognition with deep recurrent neural networks. In *Proceedings of ICASSP*, pages 6645–6649.

Anmol Gulati et al. 2020. Conformer: Convolution-augmented transformer for speech recognition. In *Proceedings of Interspeech*, pages 5036–5040.

Awni Hannun et al. 2014. Deep Speech: Scaling up end-to-end speech recognition. arXiv:1412.5567.

Yanzhang He et al. 2019. Streaming end-to-end speech recognition for mobile devices. In *Proceedings of ICASSP*, pages 6381–6385.

Sepp Hochreiter and Jürgen Schmidhuber. 1997. Long short-term memory. *Neural Computation*, 9(8):1735–1780.

Daniel Jurafsky and James H. Martin. 2025. *Speech and Language Processing*, 3rd edition draft. Online manuscript, https://web.stanford.edu/~jurafsky/slp3/.

Shigeki Karita et al. 2019. A comparative study on Transformer vs RNN in speech applications. In *Proceedings of IEEE ASRU*, pages 449–456.

Allison Koenecke et al. 2020. Racial disparities in automated speech recognition. *Proceedings of the National Academy of Sciences*, 117(14):7684–7689.

Tobi Olatunji et al. 2023. AfriSpeech-200: Pan-African accented speech dataset for clinical and general domain ASR. *Transactions of the Association for Computational Linguistics*, 11:1669–1685.

OpenAI. whisper-small model card. https://huggingface.co/openai/whisper-small (read 2026-12-01).

Daniel S. Park et al. 2019. SpecAugment: A simple data augmentation method for automatic speech recognition. In *Proceedings of Interspeech*, pages 2613–2617.

Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, and Ilya Sutskever. 2023. Robust speech recognition via large-scale weak supervision. In *Proceedings of ICML*, pages 28492–28518.

Mike Schuster and Kuldip K. Paliwal. 1997. Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing*, 45(11):2673–2681.

Ashish Vaswani et al. 2017. Attention is all you need. In *Advances in NeurIPS 30*, pages 5998–6008.

Paul J. Werbos. 1990. Backpropagation through time: What it does and how to do it. *Proceedings of the IEEE*, 78(10):1550–1560.

---

# Compiler notes (NOT part of the report)

## What changed from the PDF draft
- Section A: kept the PDF's argument and references; added Perfect's worked example (A.1), the AfriSpeech Table 4
  domain-shift evidence (Table 2, from ADR-1), the Vaswani and Olatunji quotes checked by Perfect, and a
  recommendation adapted to clinical dictation (dictation layer, clinician check). Dropped the 2009 Jurafsky and
  Martin edition, Rabiner, Pascanu, Cho, Bahdanau, Sak and Panayotov because the shortened text no longer cites
  them; add them back if you restore those sentences.
- Section B: replaced the "Ayamra Dictate" prototype (browser capture, vocabulary prompts, spoken-command layer,
  "dear doctor mensah" test). That code is not in the group repo and has no evidence file, so it cannot be claimed.
  Replaced the "not yet measured" result with our measured WER and error analysis.

## Claim to evidence map (for the integrator check)
| Claim | Source |
|---|---|
| dev 3,227 clips; 146 eligible; seed 42; longest 26.0 s; 4 speakers 9/5/3/3; artefacts; junk reference | evidence/d1-manifest-build.txt |
| same 20 clips from an independent script | evidence/d1-independent-check.txt |
| 323 words, 239.0 s audio | report/integrator-checks.md (results check, 2026-12-04) |
| WER 0.3065, S46 D1 I52, 0 failed | evidence/s1-whisper-small-d1.summary.txt, experiments/log.md |
| 43.9 s run time; 0.18 × real time = 43.9 / 239.0 | evidence/s1-whisper-small-d1.log.txt + the line above |
| 0.2755 and 0.2090 diagnostics; 14 artefacts | evidence/s1-whisper-small-d1.sensitivity.txt |
| per-clip spread, 24/99, 0.2500, median 0.2679 | evidence/s1-whisper-small-d1.per-clip.txt (new, experiments/per_clip_spread.py) |
| error examples (suppository, matters, actual ventricular, tumor, acute MI) | evidence/s1-whisper-small-d1.csv, evidence/s1-ear-check.txt |
| RNN WER 1.0217, 23 words right, examples, data mix, loss and validation WER, 7.3 min, T4 | evidence/s1-rnn-d1.* , experiments/log.md |
| dataset licence | evidence/DATA-LICENCE.md |
| jiwer 2,000 pairs, 0 differences | evidence/e1-wer-pytest.txt, ADR-3 |
| 51 passed, 1 skipped | evidence/m3-demo-pytest.txt |
| 4.33 M parameters; smoke test | evidence/s1-rnn-smoke.txt (PR #20, not yet merged) |
| Figure 1 wiring: app → pipeline → input checks → model; run_eval → load_and_check → same model; `rnn:<checkpoint>` | src/demo/app.py, src/demo/pipeline.py, src/evaluation/run_eval.py lines 27-29 and 61, src/demo/whisper_model.py `make_transcriber` (the `rnn:` option is on PR #20) |
| Figure 2 RNN: conv stride 2, 3 BiLSTM layers, 256 hidden, 38 characters + blank, greedy decoding, 25 ms/10 ms | src/models/rnn_ctc.py on PR #20 (lines 26-34, 66-118); re-check if #20 changes before merging |
| Figure 2 Whisper: 30 s chunks, English, transcribe | src/demo/whisper_model.py; 680,000 h from Radford et al. (2023) [CHECK]; encoder/decoder description from Radford et al. and the model card |
| 57,819 train clips; 1 test id also in train; 0 test speakers in train; exclusion rule | evidence/adr5-train-check.txt and src/models/train_rnn.py (merged in PR #20) |
| 73 of 3,227 dev clips also in train; same path, transcript, duration; 0 same speaker label; 69 different accent; 1 in test set; audio bytes identical | evidence/dev-train-duplicates.txt (PR #26, Elise) |
| worst clip text ("adnexa ... ovarian mass" → "nexus ... variant methods") | evidence/s1-whisper-small-d1.csv |
| Table 2 numbers, 244M | ADR-1 (Table 4 read by web fetch; check in the PDF) |

## Must do before the PDF
1. [TBD] gaps filled 2026-12-05 (RNN result, junk clip, licence). Team to confirm ADR-6.
2. **[CHECK]** Table 1 numbers, the Karita "13 of 15", Whisper "680,000 hours" and "55%" against the papers;
   Jurafsky and Martin chapter/section numbers against the current SLP3 draft (chapter numbers change between
   drafts). These came from the PDF draft; nobody on the team has recorded reading them.
3. Q1 owner checklist (report/sections/02-q1-rnns.md): Elman, Bengio, Hochreiter, Graves 2006 still unread in full.
4. Add any newly used source to knowledge/reading-list.md (Karita, Radford, Gulati, Baevski, Park, Amodei, Hannun,
   Chan, Graves 2012, He, Koenecke, Schuster, Werbos, Jurafsky and Martin are not on it yet).
5. Paste into the ACL template; check under 10 pages; GitHub link visible on page 1.
Figures 1 and 2 are PNGs in report/figures/ (regenerate: `python report/figures/make_figures.py`). In the
   two-column ACL layout, Figure 1 needs the full page width (figure*); Figure 2 can be full width or cut to one column.
6. Section owners (Opei: Q2 and Results; Elise: Q3 and Data; Perfect: Q1 and Models) should read and rewrite
   their parts in their own words; they must be able to explain them in the viva.
