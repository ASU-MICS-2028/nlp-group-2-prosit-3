# 2. What are RNNs, and how could they transcribe doctors' notes? (Q1)

Owner: Perfect. Status: AI draft (Claude, 2026-12-01), checked by: nobody yet. Rewrite in your own words.
Budget: about 1.25 pages. Sources were confirmed from abstracts and official listings only; read the
marked sections of each paper before final submission.

---

## 2.1 An RNN in plain words

Speech is a sequence: what a doctor says now depends on what they said a moment ago. A **recurrent neural
network (RNN)** reads a sequence one step at a time and keeps a running summary of what it has seen so far,
called the **hidden state**. At each step it combines the new input with that summary, then passes the updated
summary on to the next step (Elman, 1990).

For one step $t$, with input $x_t$ and previous hidden state $h_{t-1}$:

$$h_t = \tanh(W_x x_t + W_h h_{t-1} + b)$$

The same weights $W_x$, $W_h$ and $b$ are reused at every step, which is why an RNN can read sequences of any length.

**Worked example (one number per step).** Let $W_x = 0.5$, $W_h = 0.8$, $b = 0$, start with $h_0 = 0$, and feed
the inputs $x = (1, 0, 0)$: a "sound" at step 1, then silence.

| Step | Calculation | $h_t$ |
|---|---|---|
| 1 | $\tanh(0.5 \cdot 1 + 0.8 \cdot 0)$ | 0.462 |
| 2 | $\tanh(0.5 \cdot 0 + 0.8 \cdot 0.462)$ | 0.354 |
| 3 | $\tanh(0.5 \cdot 0 + 0.8 \cdot 0.354)$ | 0.276 |

The network still "remembers" the sound at step 3, but the memory fades at every step.

## 2.2 The memory problem, and LSTM

That fading is the central weakness of plain RNNs. When the network is trained, the error signal has to travel
backwards through every step, and it gets multiplied by a similar factor each time. If that factor is below 1, the
signal shrinks towards zero (a **vanishing gradient**). For example, $0.8^{50} \approx 0.00001$, so after 50 steps
almost nothing is left to learn from. (More exactly, the factor at each step is $W_h$ times the slope of tanh, and
that slope is at most 1, so 0.8 is the best case in our example.) Bengio, Simard and Frasconi (1994) showed that gradient-based learning gets
harder as the dependencies to be learned get longer.

The **Long Short-Term Memory (LSTM)** network (Hochreiter and Schmidhuber, 1997) adds a separate memory cell and
**gates**: small learned switches that decide what to write into memory, what to keep and what to output. This
keeps the error signal from decaying over long gaps, and LSTMs learned long-lag tasks that earlier RNNs could not.

## 2.3 How an RNN turns speech into text

A speech recogniser built from RNNs has four parts:

1. **Features.** The recording (16,000 numbers per second for 16 kHz audio) is cut into short overlapping
   frames, and each frame becomes a small vector describing which frequencies are present (a spectrogram).
2. **Recurrent layers.** Several stacked LSTM layers read the frames. **Bidirectional** LSTMs read the frames
   both forwards and backwards, so each frame "sees" what was said before and after it; Graves, Mohamed and
   Hinton (2013) used them for speech.
3. **Output per frame.** For every frame, the network gives a probability for each letter, plus a special
   **blank** symbol.
4. **CTC.** Audio has far more frames than the text has letters, and we do not know which frame belongs to which
   letter. **Connectionist Temporal Classification (CTC)** (Graves et al., 2006) solves this: it trains the RNN
   on unsegmented audio–text pairs by adding up every frame-to-letter alignment that produces the right text. At
   prediction time, repeated letters are merged and blanks removed. For example, `h h e - l l - l o o` becomes
   `hello`.

This is a real, proven design. Graves, Mohamed and Hinton (2013) trained deep bidirectional LSTMs end-to-end and
reached 17.7% phoneme error on the TIMIT benchmark, which they reported as the best score at the time. That
result came from an RNN transducer (a related end-to-end method that adds a second network over the output
letters) with pretraining, not from plain CTC. It is also an error rate on phonemes in read American English, not
WER on accented clinical speech.

## 2.4 What this means for Ayamra

Could Ayamra build its dictation system this way? **Yes, in principle.** The design takes a doctor's recording
and produces text, with no hand-made rules about pronunciation. Our own small LSTM + CTC model (task S1) will
follow the pipeline above.

The questions are cost and accuracy:
- An RNN must process the frames **one after another**, so training cannot be spread across the whole recording
  at once. Vaswani et al. (2017) call this sequential nature a barrier: it "precludes parallelization within
  training examples".
- A model trained **from scratch** must learn everything about speech from Ayamra's own labelled recordings, and
  accented, clinical, labelled speech is scarce: Olatunji et al. (2023) state that speech data is "non-existent
  for the majority of African accents".

Section 3 (Q2) compares this with the alternatives and tests it on the same AfriSpeech clips.

---

## References (for this section)
- Elman, J. L. (1990). Finding structure in time. *Cognitive Science*, 14(2), 179–211.
- Bengio, Y., Simard, P., and Frasconi, P. (1994). Learning long-term dependencies with gradient descent is
  difficult. *IEEE Transactions on Neural Networks*, 5(2), 157–166.
- Hochreiter, S., and Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780.
- Graves, A., Fernández, S., Gomez, F., and Schmidhuber, J. (2006). Connectionist temporal classification:
  labelling unsegmented sequence data with recurrent neural networks. *Proceedings of ICML 2006*, 369–376.
- Graves, A., Mohamed, A., and Hinton, G. (2013). Speech recognition with deep recurrent neural networks.
  *ICASSP 2013*. arXiv:1303.5778.
- Vaswani, A., et al. (2017). Attention is all you need. *NeurIPS 2017*. arXiv:1706.03762.
- Olatunji, T., et al. (2023). AfriSpeech-200: Pan-African accented speech dataset for clinical and general domain
  ASR. *Transactions of the ACL*. arXiv:2310.00274.

## Before this goes in the report (owner's checklist)
- [ ] Read the abstract and the intro of each paper above; check every sentence that cites it.
- [x] Graves et al. (2013): 17.7% on TIMIT, bidirectional LSTM (full text read 2026-12-01; the 17.7% is the
  RNN transducer with pretraining, wording fixed).
- [x] Vaswani 2017 and Olatunji 2023 quotes checked in the full text (2026-12-01).
- [ ] Still unread in full: Elman 1990, Bengio 1994, Hochreiter 1997, Graves 2006 (PDFs were unreadable for us).
- [ ] Rewrite 2.1–2.4 in your own words; keep the worked example.
- [ ] Cut to fit about 1.25 pages in the ACL template.
- [ ] Bullet points in 2.4 become prose in the final report.
