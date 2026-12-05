# Lessons: the project in plain words

Written for the team, to study from. Dated by when the idea came up in the work.
Status: AI draft (Claude), checked by: nobody yet. Replace with your name once you have read and confirmed it.
Numbers here come from `experiments/log.md` and `evidence/`; paper claims name their source.

---

## 2026-12-01 · Lesson A: a benchmark score does not travel
**Idea:** a model that scores well on one kind of audio can do badly on another (**domain shift**).
In the AfriSpeech-200 paper (Olatunji et al., 2023, Table 4), wav2vec2-large-960h gets 0.062 WER on LibriSpeech
(read American audiobooks) but 0.717 on AfriSpeech test; whisper-small gets 0.167 and 0.391.
**For Ayamra:** never choose a model by its famous score. Test it on speech like your doctors'.
These are the paper's numbers, not ours.

## 2026-12-01 · Lesson B: getting a few clips out of a huge dataset
**Idea:** the dataset is stored as **Parquet** files. Parquet lets you read single columns, in blocks of rows
(**row groups**). We read only the small text columns, chose clips, then downloaded only the blocks holding them.
**Why it mattered:** the laptop disk was nearly full and the usual streaming loader hung.

## 2026-12-01 · Lesson C: how we count mistakes (WER)
WER = (substitutions + deletions + insertions) / number of words in the correct text.

First real clip, after removing capitals and punctuation:

| Correct | rickets | in | growing | children | 2 | | |
|---|---|---|---|---|---|---|---|
| Whisper | rickets | in | growing | children | too | full | stop |
| Mistake | | | | | substitution | insertion | insertion |

3 mistakes / 5 words = 0.60 (run `m2-pilot-1`). Every medical word was right.
- We clean both texts the same way first (**normalisation**, ADR-3). Numbers are not converted.
- Over many clips we add all mistakes and all words, then divide once (**corpus WER**).
- WER can go above 1, because extra words have no limit.
- WER treats every word equally: a wrong drug name costs the same as a wrong "the".

## 2026-12-01 · Lesson D: our first real result (whisper-small, 20 clips)
Run `s1-whisper-d1`: **WER 0.3065** (99 mistakes in 323 words). 20 clinical Setswana-accented clips, 4 speakers.
Three kinds of mistake:
1. Punctuation spoken aloud ("comma", "full stop") written as words.
2. Errors in the correct text itself (words glued together, such as "Ifneeded").
3. Real clinical errors: suppository → supervisory, metastases → matters.

A side calculation removing some of kinds 1 and 2 gives 0.2090. It is **not** our headline number.
Limit: always say "on 20 clinical Setswana clips", never "on African accents".

## 2026-12-01 · Lesson E: what an RNN is
**RNN (recurrent neural network):** reads a sequence one step at a time and carries a memory (**hidden state**).
h_t = tanh(W_x x_t + W_h h_(t-1) + b)
With W_x = 0.5, W_h = 0.8, b = 0 and inputs 1, 0, 0 the memory is 0.462, then 0.354, then 0.276: it fades.
**Vanishing gradient:** during training the correction signal is multiplied back through every step; if the factor
is below 1 it shrinks (0.8^50 is about 0.00001), so early sounds stop teaching the network.
**LSTM:** an RNN with a memory cell and **gates** (learned switches: what to write, keep, output) so memory lasts.
**Bidirectional:** one LSTM reads forwards, another backwards, so each moment sees past and future.
Source: report/sections/02-q1-rnns.md and its reference list.

## 2026-12-01 · Lesson F: CTC, matching sound to letters
Audio has far more time steps than the text has letters, and nobody marked which step is which letter.
**CTC** (Graves et al., 2006): the network outputs a letter or a **blank** at every step. Merge repeats, then
remove blanks: `h h e - l l - l o o` → `hello`. The blank between the two l groups keeps the double l.
Training adds up every step-by-step path that collapses to the correct text.

## 2026-12-01 · Lesson G: RNN versus transformer
An RNN must process steps one after another. A **transformer** looks at all positions together using attention, so
training can run in parallel (Vaswani et al., 2017). **Whisper** is a transformer that was pretrained by others on
far more audio than we have; we use it as it is (**zero-shot**).

## 2026-12-02 · Lesson H: comparing fairly, and leakage
- Same test clips, same scoring code for both models.
- Test clips must never be used in training (**leakage**: the model would be examined on what it has seen).
- Our check of the `train` split (evidence/adr5-train-check.txt): none of the 4 test speakers appear in it, but 1
  of the 20 test clip ids does. So the training code excludes test ids and test transcripts.
- Our two models differ in more than "RNN or transformer": data size and pretraining differ too. So the result
  can only say "our small RNN with our budget versus pretrained Whisper-small".

## 2026-12-04 · Lesson I: how our own RNN works, step by step
1. **Features:** every 10 ms of sound becomes 80 numbers, the energy in 80 pitch bands (**log-mel**).
2. **Convolution:** halves the number of time steps, so training is faster.
3. **Three bidirectional LSTM layers** read the steps.
4. **Output:** for each step, a score for every character and the blank.
5. **Training:** the **CTC loss** says how unlikely the correct text is; the weights are adjusted to lower it.
   One pass over all training clips is an **epoch**.
6. **Decoding:** take the best symbol per step, merge repeats, remove blanks.
7. **Testing:** the same 20 clips and WER code as Whisper.

Code: `src/models/rnn_ctc.py` (model), `src/models/train_rnn.py` (data and training),
`notebooks/s1_rnn_colab.ipynb` (run on a free GPU). Training clips come from `train`; 100 of them are held out to
watch progress (**validation**). A **checkpoint** is saved after each epoch so a disconnect loses little.
Our expectation (a guess until the run): a very high WER, because the model starts from nothing with a few hours
of audio.

## 2026-12-05 · Lesson J: our RNN's result, and how to read it
On the same 20 clips: **our RNN 1.0217, whisper-small 0.3065** (runs `s1-rnn-d1`, `s1-whisper-d1`).
- 1.0217 means more mistakes (330) than there are correct words (323). Only 23 words came out right.
- The **loss** (practice error) fell from 3.91 to 0.97, but WER on 100 clips it did not learn from stayed near 1:
  it got better on what it practised, not on new speech.
- Why it is far behind: it started from nothing with about 5 hours of mixed-accent audio and minutes of training;
  Whisper was pretrained by others on far more audio. These are several differences at once, so we cannot say how
  much is due to "RNN" itself.
- If asked "would more training fix it?": we did not test that.

---

## Not yet covered
- Transformer attention in detail and how Whisper's decoder writes text.

## Look it up (each also in knowledge/reading-list.md)
- Olatunji et al. (2023), AfriSpeech-200, TACL, arXiv:2310.00274. `sure`
- Graves et al. (2006), Connectionist temporal classification, ICML. `sure` (not read in full by us)
- Hochreiter and Schmidhuber (1997), Long short-term memory, Neural Computation. `sure` (not read in full by us)
