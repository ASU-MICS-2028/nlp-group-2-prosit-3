"""Tests for the S1 RNN/CTC code. No downloads; the audio here is random noise."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from demo.whisper_model import make_transcriber
from models.rnn_ctc import (BLANK, CHAR_TO_ID, N_MELS, RnnCtc, ctc_collapse, encode_text, load_model, log_mel)
from models.train_rnn import load_test_exclusions, skip_reason, train, with_retries


def ids(text: str) -> list[int]:
    return [BLANK if c == "_" else CHAR_TO_ID[c] for c in text]


def test_ctc_collapse_merges_repeats_and_drops_blanks():
    assert ctc_collapse(ids("hhe_l_lloo")) == "hello"


def test_text_is_normalised_like_the_wer_code():
    assert encode_text("Fever, 2 days.") == ids("fever 2 days")
    assert encode_text("...") == []


def test_features_have_80_bands_every_10_ms():
    features = log_mel(np.random.default_rng(0).normal(size=16_000).astype(np.float32), 16_000)
    assert features.shape == (101, N_MELS)


@pytest.mark.parametrize("samples,rate", [(np.zeros(16_000), 8_000), (np.zeros(10), 16_000)])
def test_features_reject_wrong_rate_and_too_short_audio(samples, rate):
    with pytest.raises(ValueError):
        log_mel(samples.astype(np.float32), rate)


def test_model_output_lengths_and_size():
    model = RnnCtc()
    out, lengths = model(torch.zeros(2, 101, N_MELS), torch.tensor([101, 60]))
    assert out.shape[:2] == (2, 51) and lengths.tolist() == [51, 30]
    assert 3_000_000 < sum(p.numel() for p in model.parameters()) < 6_000_000


def test_test_clips_are_never_eligible_for_training(tmp_path):
    manifest = tmp_path / "m.csv"
    manifest.write_text("id,reference\nA,The patient has fever.\n", encoding="utf-8")
    test_ids, texts = load_test_exclusions(manifest)
    base = {"audio_id": "B", "transcript": "no fever today", "duration": 3.0}
    check = lambda **change: skip_reason({**base, **change}, test_ids, texts, 20.0)
    assert check() is None
    assert check(audio_id="A") == "test id"
    assert check(transcript="the patient has FEVER") == "test transcript"
    assert check(duration=40.0) == "duration"
    assert check(transcript="!!") == "empty transcript"
    assert check(transcript="x" * 500) == "text too long for audio"


def test_empty_test_manifest_is_refused(tmp_path):
    manifest = tmp_path / "m.csv"
    manifest.write_text("id,reference\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_test_exclusions(manifest)


def fake_clips():
    rng = np.random.default_rng(0)
    return [{"features": torch.from_numpy(rng.normal(size=(40, N_MELS)).astype(np.float32)),
             "target": encode_text(text), "reference": text} for text in ["ab", "cd", "ef"]]


def test_training_learns_saves_resumes_and_transcribes(tmp_path):
    train(fake_clips(), tmp_path, epochs=2, batch_size=2, lr=1e-2, seed=0, n_val=1, hidden=32)
    checkpoint = train(fake_clips(), tmp_path, epochs=25, batch_size=2, lr=1e-2, seed=0, n_val=1, hidden=32)
    lines = (tmp_path / "history.csv").read_text().strip().splitlines()[1:]
    assert [int(line.split(",")[0]) for line in lines] == list(range(1, 26))  # resumed, not restarted
    assert float(lines[-1].split(",")[1]) < float(lines[0].split(",")[1])  # loss went down
    assert load_model(checkpoint).config["hidden"] == 32
    text = make_transcriber(f"rnn:{checkpoint}")(np.zeros(16_000, dtype=np.float32), 16_000)
    assert isinstance(text, str)


def test_missing_checkpoint_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        make_transcriber(f"rnn:{tmp_path / 'nothing.pt'}")


def test_downloads_are_retried_then_fail_loudly():
    calls = []

    def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TimeoutError
        return "ok"

    assert with_retries(flaky, "x", wait=0) == "ok" and len(calls) == 3
    with pytest.raises(RuntimeError):
        with_retries(lambda: 1 / 0, "x", attempts=2, wait=0)
