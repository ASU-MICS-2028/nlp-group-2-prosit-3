# Reading list

Add a source here only when we actually use it. Status: sure | check it exists | verified (opened and read, with date).

| Source | Used for | Status | Read by |
|---|---|---|---|
| AfriSpeech-200 dataset card (https://huggingface.co/datasets/intronhealth/afrispeech-200), from the brief | all dataset facts | sure it exists; not yet read | |
| [evie-8 AfriSpeech-200 Dataset Viewer](https://huggingface.co/datasets/evie-8/afrispeech-200) | ADR-2 pilot clip and reference transcript | verified (2026-11-24) | Elise and Codex |
| Levenshtein (1966), Binary codes capable of correcting deletions, insertions, and reversals, Soviet Physics Doklady 10(8) | edit distance behind WER (E1) | sure it exists; not opened | |
| jiwer (PyPI), v4.0.0 | second-opinion WER check in tests/test_wer_vs_jiwer.py | verified 2026-11-24 (installed and run) | Opei |
| Gradio docs, Audio component (search "gradio Audio component docs") | ADR-4 demo tool | sure it exists; not yet read | |
| Hugging Face Spaces docs, overview and free hardware (search "Hugging Face Spaces overview") | ADR-4, C3 deployment | check it exists (free-tier limits) | |
| Streamlit docs, audio input widget (search "streamlit audio input") | ADR-4 alternative | check it exists | |
| Olatunji et al. (2023), AfriSpeech-200: Pan-African Accented Speech Dataset for Clinical and General Domain ASR, TACL (arXiv 2310.00274) | ADR-1 model choice (Table 4 benchmark), Q2 | verified 2026-12-01 (Table 4 read via web fetch); Table 4 checked in the PDF 2026-12-06, all quoted numbers match | Perfect + Claude; Elise (PDF check) |
| openai/whisper-small model card (https://huggingface.co/openai/whisper-small) | ADR-1 main model: size, licence, 30 s limit | verified 2026-12-01 | Perfect + Claude |
| facebook/wav2vec2-base-960h model card (https://huggingface.co/facebook/wav2vec2-base-960h) | ADR-1 optional model | verified 2026-12-01 | Perfect + Claude |
| Elman (1990), Finding structure in time, Cognitive Science 14(2) | Q1: what an RNN is | exists, details confirmed 2026-12-01; full text not read | |
| Bengio, Simard & Frasconi (1994), Learning long-term dependencies with gradient descent is difficult, IEEE TNN 5(2) | Q1: vanishing gradients | exists, abstract confirmed 2026-12-01; full text not read | |
| Hochreiter & Schmidhuber (1997), Long short-term memory, Neural Computation 9(8) | Q1: LSTM | exists, abstract confirmed 2026-12-01; full text not read | |
| Graves, Fernández, Gomez & Schmidhuber (2006), Connectionist temporal classification, ICML | Q1: CTC | exists, listing confirmed 2026-12-01; abstract and full text not read | |
| Graves, Mohamed & Hinton (2013), Speech recognition with deep recurrent neural networks, ICASSP (arXiv 1303.5778) | Q1: RNNs for speech, 17.7% TIMIT | exists, abstract confirmed 2026-12-01; full text not read | |
| Karita et al. (2019), A comparative study on Transformer vs RNN in speech applications, IEEE ASRU, 449-456 | Report A.3 (Q2): transformers beat RNNs on 13 of 15 ASR benchmarks; Table 3 | check it exists; online check blocked 2026-12-06 (site not reachable from the AI session) | to check: Opei (confirm "13 of 15") |
| Park et al. (2019), SpecAugment: A simple data augmentation method for automatic speech recognition, Interspeech, 2613-2617 | Report Table 1: LAS + SpecAugment 2.5 / 5.8 WER on LibriSpeech | check it exists; online check blocked 2026-12-06 (site not reachable from the AI session) | to check: Opei (both numbers, with LM) |
| Gulati et al. (2020), Conformer: Convolution-augmented transformer for speech recognition, Interspeech, 5036-5040 | Report Table 1: Conformer-L 1.9 / 3.9 | check it exists; online check blocked 2026-12-06 (site not reachable from the AI session) | to check: Opei (both numbers, with external LM) |
| Baevski, Zhou, Mohamed & Auli (2020), wav2vec 2.0: A framework for self-supervised learning of speech representations, NeurIPS 33, 12449-12460 | Report Table 1: wav2vec 2.0 Large 1.8 / 3.3 | check it exists; online check blocked 2026-12-06 (site not reachable from the AI session) | to check: Opei (both numbers) |
| Amodei et al. (2016), Deep Speech 2: End-to-end speech recognition in English and Mandarin, ICML, 173-182 | Report Table 1: Deep Speech 2 5.3 / 13.3 | check it exists; online check blocked 2026-12-06 (site not reachable from the AI session) | to check: Opei (both numbers, likely in a results table, not the abstract) |
| Radford, Kim, Xu, Brockman, McLeavey & Sutskever (2023), Robust speech recognition via large-scale weak supervision, ICML, 28492-28518 (Whisper) | Report Table 1 (large-v2 2.7 / 5.2); 680,000 h training audio; about 55% fewer errors than a LibriSpeech-only model out of domain (A.3, A.4) | check it exists; online check blocked 2026-12-06 (site not reachable from the AI session) | to check: Elise (680,000 h and 55%), Opei (2.7 / 5.2) |
| Jurafsky & Martin (2026), Speech and Language Processing, 3rd edition draft (August 2026 release), online manuscript | Report intro and A.1-A.2: ASR task definition, RNN background; cites ch. 8, ch. 16, sections 16.1, 16.2, 16.4 | check it exists; online check blocked 2026-12-06 (site not reachable from the AI session) | to check: Perfect (chapter and section numbers match the current draft) |
| Chan, Jaitly, Le & Vinyals (2016), Listen, attend and spell, ICASSP, 4960-4964 | Report A.2 / Table 3: LAS as an RNN-based encoder-decoder recogniser | check it exists; online check blocked 2026-12-06 (site not reachable from the AI session) | to check: Perfect |
| He et al. (2019), Streaming end-to-end speech recognition for mobile devices, ICASSP, 6381-6385 | Report A.2, Table 3, A.4: streaming RNN-T on phones | check it exists; online check blocked 2026-12-06 (site not reachable from the AI session) | to check: Perfect |
| Koenecke et al. (2020), Racial disparities in automated speech recognition, PNAS 117(14), 7684-7689 | Report A.3: commercial ASR shows large error gaps between speaker groups | check it exists; online check blocked 2026-12-06 (site not reachable from the AI session) | to check: Elise |
| Schuster & Paliwal (1997), Bidirectional recurrent neural networks, IEEE Trans. Signal Processing 45(11), 2673-2681 | Report A.2: bidirectional RNNs (our BiLSTM) | check it exists; online check blocked 2026-12-06 (site not reachable from the AI session) | to check: Perfect (IEEE paywall: library access may be needed) |
| Werbos (1990), Backpropagation through time: What it does and how to do it, Proc. IEEE 78(10), 1550-1560 | Report A.1: training RNNs with backpropagation through time | check it exists; online check blocked 2026-12-06 (site not reachable from the AI session) | to check: Perfect (IEEE paywall: library access may be needed) |

Candidates (not yet used, see knowledge/understanding.md section 6).
