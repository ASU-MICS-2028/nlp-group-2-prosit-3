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

Candidates (not yet used, see knowledge/understanding.md section 6).
