"""Tests for models.transcribe that need no downloads and no model (PLAN M2)."""

import io

import numpy as np
import pytest
import soundfile as sf

from evaluation.wer import evaluate_rows, load_rows
from models.transcribe import CSV_COLUMNS, TARGET_SAMPLE_RATE, decode_audio, find_index, write_csv


def test_find_index_returns_position():
    assert find_index(["a", "b", "c"], "b") == 1


def test_find_index_missing_fails_loudly():
    with pytest.raises(ValueError, match="not found"):
        find_index(["a", "b"], "z")


def test_find_index_duplicate_fails_loudly():
    with pytest.raises(ValueError, match="2 times"):
        find_index(["a", "a"], "a")


def _wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV")
    return buffer.getvalue()


def test_decode_resamples_stereo_44k_to_mono_16k():
    one_second_stereo = np.zeros((44_100, 2), dtype=np.float32)
    samples, sample_rate = decode_audio(_wav_bytes(one_second_stereo, 44_100))
    assert sample_rate == TARGET_SAMPLE_RATE
    assert samples.ndim == 1
    assert abs(len(samples) - TARGET_SAMPLE_RATE) <= 1


def test_decode_empty_bytes_fails_loudly():
    with pytest.raises(ValueError, match="no audio"):
        decode_audio(b"")


def test_csv_is_readable_by_the_wer_tool(tmp_path):
    out = tmp_path / "run.csv"
    write_csv([{"id": "x/1", "reference": "rickets in growing children", "hypothesis": "rickets in growing children",
                "accent": "setswana", "domain": "clinical", "extra": "ignored"}], out)
    assert out.read_text(encoding="utf-8").splitlines()[0] == ",".join(CSV_COLUMNS)
    assert evaluate_rows(load_rows(out))["ALL"].wer == 0.0
