# Experiment log (every run is one row; every reported number traces here)

| id | model | data subset | settings | seed | hardware | minutes | WER | notes | who ran it | raw output file |
|---|---|---|---|---|---|---|---|---|---|---|
| m3-colab-1 | openai/whisper-small, zero-shot | 1 self-recorded clip (Kobina reading a made-up clinical note; NOT AfriSpeech) | Gradio demo, English, chunk 30 s, 44.1 kHz -> 16 kHz | n/a (no sampling) | Google Colab GPU (type not recorded) | not recorded | 0.2564 (10/39, ADR-3); 0.1351 (5/37) if numbers written as digits | smoke test, not a benchmark; numbers right (format only); "three days" -> "few days", "start" -> "status" | Opei | evidence/m3-whisper-small-colab-run1.txt |
