"""Whisper adapter tests with a FAKE pipeline: no download, no torch. The real model is checked by hand (see learnings)."""

import numpy as np
import pytest

from demo.stub_model import stub_transcribe
from demo.whisper_model import CHUNK_SECONDS, make_transcriber, make_whisper_transcriber


class FakePipeline:
    def __init__(self, text=" Take two tablets daily. "):
        self.text = text
        self.calls = []

    def __call__(self, inputs, **kwargs):
        self.calls.append((inputs, kwargs))
        return {"text": self.text}


def test_adapter_passes_audio_and_settings_and_strips_text():
    fake = FakePipeline()
    built = []
    transcribe = make_whisper_transcriber("openai/whisper-tiny", build_pipeline=lambda m, d: built.append(m) or fake)
    text = transcribe(np.zeros(16_000, dtype=np.float64), 16_000)
    assert text == "Take two tablets daily."
    assert built == ["openai/whisper-tiny"]
    inputs, kwargs = fake.calls[0]
    assert inputs["sampling_rate"] == 16_000
    assert inputs["raw"].dtype == np.float32
    assert kwargs["chunk_length_s"] == CHUNK_SECONDS
    assert kwargs["generate_kwargs"] == {"language": "english", "task": "transcribe"}


def test_model_is_loaded_once_for_many_clips():
    loads = []
    transcribe = make_whisper_transcriber("m", build_pipeline=lambda m, d: loads.append(m) or FakePipeline())
    for _ in range(3):
        transcribe(np.zeros(100, dtype=np.float32), 16_000)
    assert loads == ["m"]


def test_missing_text_key_gives_empty_string():
    transcribe = make_whisper_transcriber("m", build_pipeline=lambda m, d: (lambda inputs, **kw: {}))
    assert transcribe(np.zeros(100, dtype=np.float32), 16_000) == ""


def test_stub_is_the_default(monkeypatch):
    monkeypatch.delenv("DEMO_MODEL", raising=False)
    assert make_transcriber() is stub_transcribe
    monkeypatch.setenv("DEMO_MODEL", "stub")
    assert make_transcriber() is stub_transcribe


def test_real_model_needs_transformers_installed(monkeypatch):
    # Without transformers the real model fails loudly at load time, not silently later.
    import sys

    monkeypatch.setitem(sys.modules, "transformers", None)
    with pytest.raises(ImportError):
        make_transcriber("openai/whisper-small")
