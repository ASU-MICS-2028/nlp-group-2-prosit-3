"""Demo page handler: the function behind the Transcribe button. Gradio itself is not needed here."""

import numpy as np
import pytest
import soundfile as sf

from demo.app import make_handler
from demo.stub_model import stub_transcribe


def write_tone(tmp_path, sample_rate=16_000):
    t = np.arange(sample_rate) / sample_rate
    path = tmp_path / "clip.wav"
    sf.write(path, (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), sample_rate)
    return path


def test_good_clip_shows_transcript_and_draft_warning(tmp_path):
    text, status, notes = make_handler(stub_transcribe)(str(write_tone(tmp_path)))
    assert "[stub model]" in text
    assert status.startswith("OK.") and "DRAFT" in status
    assert notes == "No changes were needed."


def test_no_audio_shows_message(tmp_path):
    text, status, _ = make_handler(stub_transcribe)(None)
    assert text == ""
    assert status.startswith("Could not transcribe.") and "No audio" in status


def test_crashing_model_shows_message(tmp_path):
    def broken(samples, sr):
        raise RuntimeError("boom")

    text, status, _ = make_handler(broken)(str(write_tone(tmp_path)))
    assert text == "" and "model failed" in status


def test_resample_note_is_shown(tmp_path):
    _, _, notes = make_handler(stub_transcribe)(str(write_tone(tmp_path, 44_100)))
    assert "44100 Hz -> 16000 Hz" in notes


def test_page_builds_when_gradio_is_installed():
    pytest.importorskip("gradio")
    from demo.app import build_app

    app = build_app(stub_transcribe)
    assert app is not None
