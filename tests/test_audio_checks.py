"""One test per input case in the M3 design. Test audio is generated here, never committed."""

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from demo import audio_checks
from demo.audio_checks import TARGET_SAMPLE_RATE, AudioError, describe, load_and_check, max_seconds


def tone(seconds: float, sample_rate: int, channels: int = 1, loudness: float = 0.3) -> np.ndarray:
    """A 440 Hz sine wave, shaped (frames, channels)."""
    t = np.arange(int(seconds * sample_rate)) / sample_rate
    wave = (loudness * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return np.repeat(wave[:, None], channels, axis=1)


def write_wav(tmp_path, samples: np.ndarray, sample_rate: int, name: str = "clip.wav"):
    path = tmp_path / name
    sf.write(path, samples, sample_rate)
    return path


def test_good_16k_mono_passes_unchanged(tmp_path):
    path = write_wav(tmp_path, tone(2.0, 16_000), 16_000)
    result = load_and_check(path)
    assert result.sample_rate == TARGET_SAMPLE_RATE
    assert result.samples.shape == (32_000,)  # 2 s x 16,000 samples per second
    assert result.notes == []


def test_44k_is_downsampled_with_note(tmp_path):
    path = write_wav(tmp_path, tone(10.0, 44_100), 44_100)
    result = load_and_check(path)
    assert result.samples.shape == (160_000,)  # 441,000 samples -> 160,000
    assert "44100 Hz -> 16000 Hz" in result.notes[0]
    assert "Warning" not in result.notes[0]


def test_8k_is_upsampled_with_warning(tmp_path):
    path = write_wav(tmp_path, tone(1.0, 8_000), 8_000)
    result = load_and_check(path)
    assert result.samples.shape == (16_000,)
    assert "Warning" in result.notes[0]


def test_stereo_is_mixed_to_mono(tmp_path):
    path = write_wav(tmp_path, tone(1.0, 16_000, channels=2), 16_000)
    result = load_and_check(path)
    assert result.samples.ndim == 1
    assert "2 channels" in result.notes[0]


@pytest.mark.parametrize("bad_path", [None, ""])
def test_no_file_given(bad_path):
    with pytest.raises(AudioError, match="No audio"):
        load_and_check(bad_path)


def test_missing_file(tmp_path):
    with pytest.raises(AudioError, match="could not be found"):
        load_and_check(tmp_path / "nope.wav")


def test_zero_byte_file(tmp_path):
    path = tmp_path / "empty.wav"
    path.write_bytes(b"")
    with pytest.raises(AudioError, match="0 bytes"):
        load_and_check(path)


def test_not_audio_file(tmp_path):
    path = tmp_path / "report.wav"  # a text file pretending to be audio
    path.write_text("this is not audio")
    with pytest.raises(AudioError, match="Could not read"):
        load_and_check(path)


def test_valid_header_but_no_frames(tmp_path):
    path = write_wav(tmp_path, np.zeros((0, 1), dtype=np.float32), 16_000)
    with pytest.raises(AudioError, match="no audio"):
        load_and_check(path)


def test_too_long(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_MAX_MINUTES", "1")  # a 1-minute limit keeps the test audio small
    path = write_wav(tmp_path, tone(61, 8_000), 8_000)
    with pytest.raises(AudioError, match="61 s long; the limit is 60 s"):
        load_and_check(path)


def test_default_limit_is_60_minutes(monkeypatch):
    monkeypatch.delenv("DEMO_MAX_MINUTES", raising=False)
    assert max_seconds() == 3600


@pytest.mark.parametrize("bad", ["abc", "0", "-5"])
def test_bad_limit_setting_falls_back_to_default(monkeypatch, bad):
    monkeypatch.setenv("DEMO_MAX_MINUTES", bad)
    assert max_seconds() == 3600


def test_describe_lengths():
    assert describe(45) == "45 s"
    assert describe(41 * 60 + 8) == "41 min 08 s"  # the 41-minute recording from the Colab test


def test_long_recording_gets_a_note_and_is_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(audio_checks, "LONG_SECONDS", 2)  # pretend "long" starts at 2 s
    path = write_wav(tmp_path, tone(3.0, 16_000), 16_000)
    result = load_and_check(path)
    assert result.samples.shape == (48_000,)  # nothing cut off
    assert "Long recording (3 s)" in result.notes[0]


def test_silent(tmp_path):
    path = write_wav(tmp_path, np.zeros((16_000, 1), dtype=np.float32), 16_000)
    with pytest.raises(AudioError, match="No sound"):
        load_and_check(path)


# --- Other file formats (phone M4A, browser WEBM, MP3, OGG). Made with ffmpeg here, never committed. ---
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")


def encode(tmp_path, suffix: str, codec_args: list[str], sample_rate: int = 44_100, channels: int = 2):
    """Write a 2 s tone as WAV, then let ffmpeg turn it into another format."""
    wav = write_wav(tmp_path, tone(2.0, sample_rate, channels=channels), sample_rate, name="source.wav")
    out = tmp_path / f"clip{suffix}"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(wav), *codec_args, str(out)],
        check=True, capture_output=True,
    )  # fmt: skip
    return out


@needs_ffmpeg
@pytest.mark.parametrize(
    ("suffix", "codec_args", "needs_conversion"),
    [
        (".mp3", ["-c:a", "libmp3lame"], False),  # soundfile reads MP3 itself (libsndfile 1.1+)
        (".ogg", ["-c:a", "libvorbis"], False),
        (".flac", [], False),
        (".m4a", ["-c:a", "aac"], True),  # iPhone / WhatsApp voice notes
        (".webm", ["-c:a", "libopus"], True),  # what browsers record
    ],
)
def test_common_formats_become_16k_mono(tmp_path, suffix, codec_args, needs_conversion):
    path = encode(tmp_path, suffix, codec_args)
    result = load_and_check(path)
    assert result.sample_rate == TARGET_SAMPLE_RATE
    assert result.samples.ndim == 1
    assert abs(len(result.samples) - 2 * TARGET_SAMPLE_RATE) < 0.1 * TARGET_SAMPLE_RATE  # about 2 s; codecs pad a bit
    assert any("2 channels" in n for n in result.notes)  # stereo still reported after conversion
    assert any("-> 16000 Hz" in n for n in result.notes)
    assert any("ffmpeg" in n for n in result.notes) == needs_conversion


@needs_ffmpeg
def test_long_m4a_is_still_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("DEMO_MAX_MINUTES", "1")
    wav = write_wav(tmp_path, tone(65, 16_000), 16_000, name="long.wav")
    m4a = tmp_path / "long.m4a"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(wav), "-c:a", "aac", str(m4a)], check=True)
    with pytest.raises(AudioError, match="longer than 60 s; the limit is 60 s"):  # not "61 s": ffmpeg stopped at 61 s
        load_and_check(m4a)


@needs_ffmpeg
def test_garbage_with_audio_name_fails_cleanly(tmp_path):
    path = tmp_path / "voice.m4a"
    path.write_bytes(b"not really audio" * 100)
    with pytest.raises(AudioError, match="Supported formats"):
        load_and_check(path)


def test_without_ffmpeg_m4a_gives_clear_message(tmp_path, monkeypatch):
    path = tmp_path / "voice.m4a"
    path.write_bytes(b"pretend m4a" * 100)
    monkeypatch.setattr(audio_checks.shutil, "which", lambda name: None)
    with pytest.raises(AudioError, match="install ffmpeg"):
        load_and_check(path)


def test_stuck_conversion_times_out(tmp_path, monkeypatch):
    path = tmp_path / "voice.m4a"
    path.write_bytes(b"pretend m4a" * 100)
    monkeypatch.setattr(audio_checks.shutil, "which", lambda name: "/usr/bin/ffmpeg")

    def stuck(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=60)

    monkeypatch.setattr(audio_checks.subprocess, "run", stuck)
    with pytest.raises(AudioError, match="took too long"):
        load_and_check(path)
