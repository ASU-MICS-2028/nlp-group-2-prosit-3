"""Our own small RNN speech recogniser: log-mel features -> bidirectional LSTM -> CTC (PLAN S1, ADR-5).

Pipeline for one recording:
  samples (16,000 per second)
  -> log-mel features: one 80-number vector every 10 ms
  -> a convolution that halves the number of time steps (one every 20 ms, so training is faster)
  -> 3 bidirectional LSTM layers (each step sees what came before and after)
  -> for every step, a score for each character plus the CTC "blank"
  -> greedy decoding: take the best symbol per step, merge repeats, drop blanks.

Text is prepared with the same `normalise` as the WER code (ADR-3), so the model learns the text we score.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import librosa
import numpy as np
import torch
from torch import nn

from evaluation.wer import normalise

SAMPLE_RATE = 16_000
N_MELS = 80
N_FFT = 400  # 25 ms window
HOP = 160  # 10 ms step
BLANK = 0  # CTC blank is symbol number 0
ALPHABET = " 'abcdefghijklmnopqrstuvwxyz0123456789"
CHAR_TO_ID = {char: i + 1 for i, char in enumerate(ALPHABET)}
ID_TO_CHAR = {i: char for char, i in CHAR_TO_ID.items()}
VOCAB_SIZE = len(ALPHABET) + 1  # + blank


def encode_text(text: str) -> list[int]:
    """Transcript -> list of symbol numbers. Characters outside our alphabet (e.g. accented letters) are dropped."""
    kept = "".join(c for c in normalise(text) if c in CHAR_TO_ID)
    return [CHAR_TO_ID[c] for c in " ".join(kept.split())]


def ctc_collapse(ids: list[int]) -> str:
    """CTC rule: merge repeated symbols, then remove blanks. h h e _ l _ l o o -> hello."""
    out, previous = [], None
    for i in ids:
        if i != previous and i != BLANK:
            out.append(ID_TO_CHAR[i])
        previous = i
    return " ".join("".join(out).split())


def log_mel(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Samples -> (time steps, 80) log-mel features, each of the 80 bands scaled to mean 0 and spread 1."""
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {sample_rate} Hz")
    if len(samples) < N_FFT:
        raise ValueError("recording is shorter than one 25 ms window")
    mel = librosa.feature.melspectrogram(
        y=np.asarray(samples, dtype=np.float32), sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS
    )
    features = np.log(mel + 1e-6).T
    return ((features - features.mean(axis=0)) / (features.std(axis=0) + 1e-5)).astype(np.float32)


class RnnCtc(nn.Module):
    def __init__(self, hidden: int = 256, layers: int = 3, dropout: float = 0.2):
        super().__init__()
        self.config = {"hidden": hidden, "layers": layers, "dropout": dropout}
        self.conv = nn.Conv1d(N_MELS, hidden, kernel_size=5, stride=2, padding=2)
        self.lstm = nn.LSTM(
            hidden, hidden, num_layers=layers, batch_first=True, bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.head = nn.Linear(2 * hidden, VOCAB_SIZE)

    @staticmethod
    def output_lengths(input_lengths: torch.Tensor) -> torch.Tensor:
        """Time steps left after the stride-2 convolution."""
        return (input_lengths - 1) // 2 + 1

    def forward(self, features: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """features: (batch, time, 80), padded. Returns log-probabilities (batch, time/2, symbols) and lengths."""
        x = torch.relu(self.conv(features.transpose(1, 2))).transpose(1, 2)
        out_lengths = self.output_lengths(lengths)
        packed = nn.utils.rnn.pack_padded_sequence(x, out_lengths.cpu(), batch_first=True, enforce_sorted=False)
        packed, _ = self.lstm(packed)  # packing stops the LSTM from reading the padding
        x, _ = nn.utils.rnn.pad_packed_sequence(packed, batch_first=True, total_length=x.shape[1])
        return self.head(x).log_softmax(dim=-1), out_lengths


def greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor) -> list[str]:
    best = log_probs.argmax(dim=-1)
    return [ctc_collapse(row[: int(n)].tolist()) for row, n in zip(best, lengths)]


def load_model(checkpoint: str | Path, device: str = "cpu") -> RnnCtc:
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"RNN checkpoint not found: {path}")
    state = torch.load(path, map_location=device, weights_only=True)
    model = RnnCtc(**state["config"])
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def make_rnn_transcriber(checkpoint: str | Path) -> Callable[[np.ndarray, int], str]:
    """Same shape as the Whisper adapter: (samples, sample_rate) -> text. So run_eval scores both the same way."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(checkpoint, device)

    def transcribe(samples: np.ndarray, sample_rate: int) -> str:
        features = torch.from_numpy(log_mel(samples, sample_rate)).unsqueeze(0).to(device)
        with torch.no_grad():
            log_probs, lengths = model(features, torch.tensor([features.shape[1]]))
        return greedy_decode(log_probs, lengths)[0]

    return transcribe
