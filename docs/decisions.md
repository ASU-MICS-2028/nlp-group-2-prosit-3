# Decisions (short ADRs)

Accepted ADRs are never edited, only superseded by a new one. Status: proposed | accepted | superseded by ADR-N.

## Template
### ADR-N: title
- Status:
- Date:
- Chose:
- Why:
- Gave up:
- Options considered (cost, risk):

## M0 decision status

The team accepted the current proposals on 2026-12-01. ADRs remain proposed until the team records
formal acceptance. The subset choice is a working proposal and must be checked against available rows
before D1 is marked done.

### ADR-2: AfriSpeech-200 subset
- Status: proposed
- Date: 2026-11-24
- Chose: For the first workflow check, propose one clinical Setswana clip from the `dev` split of `evie-8/afrispeech-200`. The reference transcript starts with “rickets in growing children.”
- Why: The audio plays in the viewer, and the reference transcript is visible.
- Gave up: One clip can check whether the workflow runs. It cannot tell us how well the model performs across clips or accents.
- Options considered (cost, risk): Try several clips first. That covers more examples but takes longer to run and inspect.
- Evaluation subset: use 20 clinical Setswana clips from `dev`, selected with seed 42. Keep the
  previously identified pilot clip separate from this evaluation subset. Check that 20 eligible clips
  are available before finalising the manifest.

### ADR-3: how we compute WER
- Status: proposed (team agreed to this proposal on 2026-12-01; formal ADR acceptance pending)
- Date: 2026-11-24
- Chose: our own WER code (`src/evaluation/wer.py`), word-level edit distance, corpus WER = total (S+D+I) / total N.
  Normalisation, applied the same way to reference and hypothesis: Unicode NFC, lower case, every character that is
  not a letter, digit, apostrophe or space becomes a space, then collapse spaces. Numbers are not converted to words.
- Why:
  - Every line can be explained in the viva (the evaluation owner can walk through the table by hand).
  - A test checks it against the `jiwer` library on 2,000 random pairs (0 differences, evidence/e1-wer-pytest.txt),
    so we get a library's correctness without hiding the method.
  - Corpus WER (not the mean of clip WERs) so short clips do not dominate.
  - Small normalisation only, so a capital letter or a full stop is not counted as an error, but real errors are kept.
- Gave up:
  - Number and spelling rules (e.g. Whisper's English text normaliser maps "500" and "five hundred" together). Without
    them, a model that writes numbers as words is penalised. Revisit after M2 shows what the chosen model outputs.
  - Character error rate (CER). Could be added later for drug-name analysis (C1).
- Options considered (cost, risk):
  - jiwer only: free, tested, little code. Risk: harder to explain what it does inside; its default transforms change between versions.
  - Hugging Face `evaluate` "wer" metric: free; it uses jiwer underneath (check it exists in its docs). Same risk, more dependencies.
  - Our own code (chosen): free, about 100 lines. Risk: bugs, reduced by hand-worked tests and the jiwer cross-check.

### ADR-4: demo tool for M3 (audio in, text out)
- Status: proposed (team agreed to this proposal on 2026-12-01; formal ADR acceptance pending)
- Date: 2026-11-24
- Chose: Gradio (Python), run locally first; Hugging Face Spaces only if C3 (deployment) is reached.
- Why:
  - Gradio has a ready-made audio input (upload a file or record from the microphone), so we write almost no UI code
    and spend our time on input checks (bad audio, wrong sample rate, empty transcript), which M3 requires.
  - It is plain Python, the same language as the model and WER code, so the model owner can plug in without
    learning a new tool. We start with a stub model and swap in the real one after M2.
  - Hugging Face Spaces can host Gradio apps on a free CPU tier, which fits C3 and the free-tiers rule.
    (Free-tier limits: unverified, check the Spaces docs before relying on them.)
- Gave up:
  - Less control over layout than a custom web app (Flask + HTML). Fine for a demo, not a hospital product.
  - A free CPU Space may be slow for a large model; the demo may need a small model or local runs (depends on ADR-1).
  - The demo is not a secure clinical system: no login, no patient-data handling. We must say this in the report (Section 7).
- Options considered (cost, risk):
  - Gradio: free, low effort, built for ML demos. Risk: API changes between versions, so we pin the version.
  - Streamlit: free, also simple, has an audio input widget (check it exists in the current docs). Risk: whole script
    re-runs on each interaction, slightly more work to keep a loaded model in memory (needs caching).
  - Flask + HTML page: free, full control. Risk: we have to write the front end (upload/record page) ourselves,
    much more code for no grade
    benefit; takes time away from evaluation.
  - Notebook only (Colab): zero setup. Risk: not a real "audio in, text out" app for doctors; disconnects; weak for Q4.
- To check before accepting: Gradio Audio component docs (current version), Hugging Face Spaces free hardware limits,
  Streamlit audio input docs. Nobody has opened these yet for this ADR.

### ADR-1: which models we run (M2, S1)
- Status: proposed (team agreed to this proposal on 2026-12-01; formal ADR acceptance pending)
- Date: 2026-12-01
- Chose:
  - Main model (M2): `openai/whisper-small`, zero-shot (no training on our data). Fallback if too slow or out of
    memory on our compute: `openai/whisper-base` or `openai/whisper-tiny` (same code, smaller).
  - Contrast model (S1): our own small RNN (LSTM) + CTC, trained from scratch on a small subset. This is the
    consultant's suggestion, so Q2 gets our own RNN-vs-transformer measurement on the SAME clips, split and WER code.
  - Optional (Could): `facebook/wav2vec2-base-960h` (CTC like our RNN, but pretrained) to separate "pretrained or not".
- Why (facts read 2026-12-01 from the sources below; our own numbers do not exist yet):
  - In the AfriSpeech-200 paper (Olatunji et al., 2023, Table 4), Whisper models lose much less accuracy on African
    accented speech than LibriSpeech-only models: zero-shot test WER (general/clinical/both) is 0.330/0.455/0.391 for
    whisper-small (244M params) vs 0.641/0.797/0.717 for wav2vec2-large-960h, although wav2vec2-large-960h scores
    0.062 on LibriSpeech clean vs 0.167 for whisper-small. Clinical speech is harder for every model in that table.
  - whisper-small is the smallest Whisper size in that table; larger sizes did better (whisper-medium fine-tuned on
    AfriSpeech: 0.216 test both) but are less likely to fit free compute.
  - whisper-small model card: 244M params, multilingual, Apache-2.0, built for audio up to 30 s (longer audio needs
    `chunk_length_s=30`). Sizes tiny 39M and base 74M exist on the same card.
  - The paper lists an RNN-based model (CRDNN-RNNLM, Ravanelli et al., 2021) but reports no number for it in Table 4,
    so the literature gives us no RNN figure on AfriSpeech; S1 fills that gap.
- Gave up:
  - whisper-medium/large and fine-tuning in M0 (better WER in the paper, too heavy for an unknown free compute budget;
    fine-tuning stays as C2).
  - Commercial APIs (Azure, AWS, GCP are in the paper's table): paid, against the free-tiers rule, and patient data
    would leave the hospital.
  - A strong RNN: our S1 RNN will be small and trained briefly, so it will likely score badly. We report that honestly
    as "a small RNN with our budget", not as "RNNs in general".
- Options considered (cost, risk):
  - whisper-small (chosen): free. Risk: slow on CPU, 30 s limit per chunk; unverified on our compute.
  - whisper-tiny/base: free, fast. Risk: lower accuracy; not in the paper's table, so no outside reference.
  - wav2vec2-base-960h: free, 94.4M params, 16 kHz input. Risk: trained on LibriSpeech only; its larger sibling did
    poorly on AfriSpeech in the paper.
- Not verified: compute (CPU/GPU, Colab/Kaggle) is still unknown; no model has been run by us. The paper's numbers are
  on the official AfriSpeech test set, not our evie-8 subset, so they are literature, never our result.
  The paper was read via a web fetch that was cut part-way; Table 4 came through whole. Check Table 4 in the PDF before citing.

### ADR-5: what our small RNN/CTC trains on, and where (S1 step 2)
- Status: proposed (Perfect, 2026-12-02; Opei and Elise to confirm on the PR). Colab free tier and 2,000 clips were
  agreed by Perfect on 2026-12-02; the rest of the team has not yet seen this text.
- Date: 2026-12-02
- Chose:
  - Model: bidirectional LSTM + CTC head, about 5M parameters, input 80-dim log-mel features at 16 kHz, output =
    characters + blank. This is the consultant's approach in miniature (ADR-1 contrast model).
  - Training data: 2,000 clips from the `train` split of `evie-8/afrispeech-200` (about 5-6 hours; exact hours to
    be measured and logged), picked with a fixed seed, read with the same Parquet row-group method as D1 so the full
    split is never downloaded. Same filter as the test set (clinical, Setswana) is NOT assumed: see "Open" below.
  - Test data: the same 20 D1 clips (`dev`), same `evaluation.run_eval`, same ADR-3 scoring as the whisper-small row.
    No clip, and no speaker we can detect, appears in both training and test (checked by `audio_id` and `speaker_id`).
  - Compute: free Colab GPU, checkpoint saved every epoch (notebook can disconnect). Checkpoints are never committed.
  - Seed 42 for clip choice and training; every run gets a row in `experiments/log.md` with hardware and minutes.
- Why:
  - Same test clips, split and metric as whisper-small is what makes the comparison fair (AGENTS.md rule).
  - `train` and `dev` are separate splits, so training on `train` cannot leak the test clips.
  - Full train split (57,819 clips) does not fit our time or free compute; the laptop disk is 98% full and CPU
    training would take hours.
- Gave up:
  - A strong RNN. We expect a from-scratch RNN on about 5 hours to score badly (we guess WER above 0.9; this is a
    guess, not a result). We report that as "a small RNN with our budget", never as "RNNs in general". The guess is
    checked only by the run itself.
  - Pretrained RNN encoders and language models: not "our own", and more setup.
  - Fine-tuning Whisper in this step: stays C2.
- Options considered (cost, risk):
  - 2,000 clips on Colab (chosen): free, about an hour per run. Risk: Colab disconnect or GPU quota; model may
    learn almost nothing.
  - 500 clips: faster. Risk: too little to learn letters at all; result says nothing.
  - Laptop CPU: no disconnects. Risk: hours per epoch, disk almost full.
  - Full train split: best RNN. Risk: not possible on free tier in our time.
- Open (team to decide on the PR):
  - Train on all accents/domains, or only clinical Setswana? All accents gives more data per hour of effort but a
    mismatch with the test accent; clinical Setswana only may be too few clips. Default if nobody objects: all
    accents, 2,000 clips, and report the per-accent result with `evaluation.report`.
  - Which of us runs the Colab notebook (Perfect writes the training code; Opei has used Colab before).
- Not verified: the number of training hours (clip durations are not yet measured), whether the `train` split holds
  Setswana speakers who also appear in `dev` (to be checked with `speaker_id` before training), and Colab GPU quota.
- Implementation notes (2026-12-04, while writing the code; still proposed):
  - Training clips are taken from randomly ordered parquet row groups (seed 42, at most 100 per group) instead of
    2,000 clips scattered over the whole split, which would mean downloading most of it. This is less random.
  - Excluded from training: test `audio_id`s and test transcripts (evidence/adr5-train-check.txt found 1 test id in
    `train`, 0 of the 4 test speakers). Clips under 1 s or over 20 s are skipped.
  - 100 of the 2,000 clips are held out from training to watch progress. Defaults: 30 epochs, batch 16, lr 3e-4.

### ADR-6: keep the junk-text clip in the D1 test set
- Status: proposed (Perfect, 2026-12-05; team to confirm)
- Date: 2026-12-05
- Chose: keep the clip whose reference is "Com pdf products 1302946g." in the 20-clip test set.
- Why: the speaker really reads that text (evidence/s1-ear-check.txt); dropping a clip after seeing scores would
  risk choosing results; both models are scored on it equally.
- Gave up: a test set made only of clinical sentences.
- Options considered (cost, risk): drop it and re-score (cheap; looks like picking results); keep and disclose (chosen).

## Final project

### ADR-7: final project is a faithful speech-to-clinical-note pipeline (Twi and accented English)
- Status: proposed (Perfect, 2026-12-15; team to confirm)
- Date: 2026-12-15
- Chose: continue Prosit 3 into a pipeline audio -> transcript -> note, fine-tune Whisper-small with LoRA, and measure
  omitted and invented clinical facts (docs/final-project-brief.md).
- Why: it finishes what Prosit 3 left open (C2 fine-tuning, C1 wider test set), trains a model, has a real African
  clinical use, and the harm of a wrong note gives the ethics section a concrete case. The whole team speaks Twi.
- Gave up: a patient-to-nurse translator (MHCA: too wide, app-heavy); Mesora with safe APIs and Mesora with voice input
  (mostly prompting an LLM, little training); names-in-ASR and Twi-English code-switching (riskier data).
- Options considered (cost, risk): above. Main risks: Twi data licence unverified, LoRA fit on a T4 untested, note-LLM
  not chosen (ADR-8).
