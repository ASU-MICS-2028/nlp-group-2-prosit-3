"""Input checks for the dictation demo (PLAN M3).

Every recording goes through `load_and_check` before it reaches the model.
Bad input stops with an AudioError carrying a plain message for the doctor.
Fixable input (stereo, wrong sample rate, a phone format such as M4A) is fixed, and a note says what changed.

File formats: soundfile reads WAV, FLAC, OGG/Vorbis, Opus-in-OGG and MP3 itself. Anything else (M4A/AAC from
phones, WEBM from browser recordings, AMR, ...) is first converted to WAV with the ffmpeg program, if it is installed.
"""

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

# Our settings, not facts. Change them here only.
TARGET_SAMPLE_RATE = 16_000  # typical for speech models; unverified until ADR-1 picks the model
DEFAULT_MAX_MINUTES = 60.0  # change per run with the DEMO_MAX_MINUTES environment variable
LONG_SECONDS = 5 * 60  # above this the page warns that transcription will take a while
SILENCE_RMS = 1e-3  # below this average loudness we treat the clip as silent
FFMPEG_TIMEOUT_SECONDS = 300  # converting 1 h of M4A takes well under a minute; this only stops a stuck conversion
SUPPORTED_FORMATS = "WAV, FLAC, MP3, OGG, OPUS, M4A, AAC, WEBM"  # the last four need ffmpeg


def max_seconds() -> float:
    """The length limit. Memory, not the model, sets it: 1 h at 16 kHz is about 230 MB of float32 samples, and
    Whisper reads 30 s windows one after another (whisper_model.CHUNK_SECONDS), so length only costs time."""
    try:
        minutes = float(os.environ.get("DEMO_MAX_MINUTES", DEFAULT_MAX_MINUTES))
    except ValueError:
        minutes = DEFAULT_MAX_MINUTES
    return minutes * 60 if minutes > 0 else DEFAULT_MAX_MINUTES * 60


def describe(seconds: float) -> str:
    """41 min 08 s, or 45 s: how people read a length."""
    if seconds < 120:
        return f"{seconds:.0f} s"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest:02d} s"


class AudioError(Exception):
    """Input we cannot use. The message is shown to the user as-is."""


@dataclass
class CleanAudio:
    samples: np.ndarray  # mono, float32, at TARGET_SAMPLE_RATE
    sample_rate: int
    notes: list[str] = field(default_factory=list)


def check_file(path: str | Path | None) -> Path:
    if path is None or str(path).strip() == "":
        raise AudioError("No audio was given. Please upload or record a file.")
    path = Path(path)
    if not path.is_file():
        raise AudioError("The audio file could not be found.")
    if path.stat().st_size == 0:
        raise AudioError("The audio file is empty (0 bytes).")
    return path


def read_with_soundfile(path: Path) -> tuple[np.ndarray, int]:
    """Returns samples shaped (frames, channels) and the file's sample rate. Raises if soundfile cannot read it."""
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    return samples, sample_rate


def convert_with_ffmpeg(path: Path, wav_path: Path) -> None:
    """Decode any format ffmpeg knows into a float WAV, keeping the original channels and sample rate,
    so the usual checks below still see (and report) stereo or an odd sample rate.

    -t stops one second after the limit, so a very long upload is not converted in full only to be rejected.
    """
    command = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(path),
        "-vn",  # ignore any video track (e.g. a .webm or .mp4 screen recording)
        "-t", str(max_seconds() + 1),
        "-c:a", "pcm_f32le", "-f", "wav", str(wav_path),
    ]  # fmt: skip
    subprocess.run(command, check=True, capture_output=True, timeout=FFMPEG_TIMEOUT_SECONDS)


def read_audio(path: Path, notes: list[str] | None = None) -> tuple[np.ndarray, int]:
    """Returns samples shaped (frames, channels) and the file's sample rate.

    Try soundfile first (no extra program needed); if it cannot read the format, convert with ffmpeg.
    """
    notes = [] if notes is None else notes
    try:
        samples, sample_rate = read_with_soundfile(path)
    except (RuntimeError, OSError):  # soundfile raises LibsndfileError (a RuntimeError) for unknown formats
        if shutil.which("ffmpeg") is None:
            raise AudioError(
                "Could not read this file as audio. Without the ffmpeg program only WAV, FLAC, MP3 and OGG "
                "work; install ffmpeg for M4A, AAC or WEBM, or save the recording as WAV."
            ) from None
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "converted.wav"
            try:
                convert_with_ffmpeg(path, wav_path)
                samples, sample_rate = read_with_soundfile(wav_path)
            except subprocess.TimeoutExpired as err:
                raise AudioError("Converting this file took too long. Try a shorter recording.") from err
            except (subprocess.CalledProcessError, RuntimeError, OSError) as err:
                raise AudioError(
                    f"Could not read this file as audio. Supported formats: {SUPPORTED_FORMATS}."
                ) from err
        if samples.shape[0] > max_seconds() * sample_rate:  # -t cut it 1 s past the limit: true length unknown
            raise AudioError(
                f"The recording is longer than {describe(max_seconds())}; the limit is {describe(max_seconds())}. "
                "Please split it into shorter parts."
            )
        kind = path.suffix.lstrip(".").upper() or "this"
        notes.append(f"Converted the {kind} file to WAV with ffmpeg before the checks.")
    if samples.shape[0] == 0:
        raise AudioError("The file contains no audio.")
    return samples, sample_rate


def check_duration(samples: np.ndarray, sample_rate: int, notes: list[str]) -> None:
    seconds = samples.shape[0] / sample_rate
    if seconds > max_seconds():
        raise AudioError(
            f"The recording is {describe(seconds)} long; the limit is {describe(max_seconds())}. "
            "Please split it into shorter parts."
        )
    if seconds > LONG_SECONDS:
        notes.append(
            f"Long recording ({describe(seconds)}): it is transcribed 30 s at a time, which takes a few minutes "
            "on a GPU and much longer on a CPU."
        )


def to_mono(samples: np.ndarray, notes: list[str]) -> np.ndarray:
    channels = samples.shape[1]
    if channels > 1:
        notes.append(f"Mixed {channels} channels down to 1 (mono).")
    return samples.mean(axis=1)


def check_not_silent(samples: np.ndarray) -> None:
    rms = float(np.sqrt(np.mean(samples**2)))
    if rms < SILENCE_RMS:
        raise AudioError("No sound detected. Please check the microphone and record again.")


def to_target_rate(samples: np.ndarray, sample_rate: int, notes: list[str]) -> np.ndarray:
    if sample_rate == TARGET_SAMPLE_RATE:
        return samples
    note = f"Converted sample rate {sample_rate} Hz -> {TARGET_SAMPLE_RATE} Hz."
    if sample_rate < TARGET_SAMPLE_RATE:
        note += " Warning: low-quality audio; accuracy may be lower."
    notes.append(note)
    # librosa filters out high frequencies before dropping samples, which avoids aliasing.
    return librosa.resample(samples, orig_sr=sample_rate, target_sr=TARGET_SAMPLE_RATE)


def load_and_check(path: str | Path | None) -> CleanAudio:
    """Cheap checks first, so we never resample a file we are about to reject."""
    notes: list[str] = []
    file_path = check_file(path)
    samples, sample_rate = read_audio(file_path, notes)
    check_duration(samples, sample_rate, notes)
    mono = to_mono(samples, notes)
    check_not_silent(mono)
    clean = to_target_rate(mono, sample_rate, notes)
    return CleanAudio(samples=clean.astype(np.float32), sample_rate=TARGET_SAMPLE_RATE, notes=notes)
