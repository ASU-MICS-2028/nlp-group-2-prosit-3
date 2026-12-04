"""The real speech model for the demo and for M2/S1 runs (ADR-1, proposed: openai/whisper-small, zero-shot).

It keeps the same shape as the stub: (samples, sample_rate) -> text, so the pipeline does not change.
The heavy libraries (transformers, torch) are imported only when a model is built, so the tests and the
stub demo run without them. Install them with: pip install -r requirements-model.txt

Settings below are our choices, not facts:
- language "english": AfriSpeech-200 is English spoken with African accents (dataset card), so we stop
  Whisper from guessing a different language on short or noisy clips.
- chunk_length_s 30: Whisper reads 30-second windows (model card); longer audio is cut into 30 s chunks.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any

import numpy as np

DEFAULT_MODEL = "openai/whisper-small"
FALLBACK_MODELS = ("openai/whisper-base", "openai/whisper-tiny")  # same code, smaller (ADR-1)
CHUNK_SECONDS = 30

Transcriber = Callable[[np.ndarray, int], str]


def _build_hf_pipeline(model_name: str, device: str | int | None) -> Any:
    """Load a Hugging Face ASR pipeline. Downloads the weights the first time (needs internet)."""
    from transformers import pipeline  # imported here on purpose, see module docstring

    if device is None:
        try:
            import torch

            device = 0 if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    return pipeline("automatic-speech-recognition", model=model_name, device=device)


def make_whisper_transcriber(
    model_name: str = DEFAULT_MODEL,
    device: str | int | None = None,
    build_pipeline: Callable[[str, str | int | None], Any] = _build_hf_pipeline,
) -> Transcriber:
    """Load the model ONCE and return a function the demo and the eval script can call many times.

    `build_pipeline` is only swapped in tests (a fake that needs no download).
    """
    asr = build_pipeline(model_name, device)

    def transcribe(samples: np.ndarray, sample_rate: int) -> str:
        output = asr(
            {"raw": np.asarray(samples, dtype=np.float32), "sampling_rate": sample_rate},
            chunk_length_s=CHUNK_SECONDS,
            generate_kwargs={"language": "english", "task": "transcribe"},
        )
        return str(output.get("text", "")).strip()

    return transcribe


def make_transcriber(name: str | None = None) -> Transcriber:
    """Pick a model by name: "stub" (no download), "rnn:<checkpoint>" (ours) or a Hugging Face model id.

    With no name, reads the DEMO_MODEL environment variable, default "stub" so the demo always starts.
    """
    name = (name or os.environ.get("DEMO_MODEL") or "stub").strip()
    if name == "stub":
        from demo.stub_model import stub_transcribe

        return stub_transcribe
    if name.startswith("rnn:"):  # our own S1 model: "rnn:<path to checkpoint>"
        from models.rnn_ctc import make_rnn_transcriber

        return make_rnn_transcriber(name[len("rnn:"):])
    return make_whisper_transcriber(name)
