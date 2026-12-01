"""Eval runner tests: a manifest of generated tones and a fake model, so expected WERs are known exactly."""

import csv

import numpy as np
import pytest
import soundfile as sf

from evaluation.run_eval import load_manifest, main, transcribe_rows, write_outputs


def make_clips(tmp_path):
    t = np.arange(16_000) / 16_000
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sf.write(tmp_path / "a.wav", tone, 16_000)
    sf.write(tmp_path / "b.wav", tone, 16_000)
    sf.write(tmp_path / "silent.wav", np.zeros(16_000, dtype=np.float32), 16_000)
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "id,audio_path,reference,accent,domain\n"
        "a,a.wav,take two tablets daily,twi,clinical\n"
        "b,b.wav,blood pressure is normal,yoruba,clinical\n"
        "s,silent.wav,the patient has fever,twi,general\n",
        encoding="utf-8",
    )
    return manifest


def fake_model(samples, sr):
    return "take two tablets daily"  # right for clip a, 4 substitutions for clip b


def test_paths_are_relative_to_the_manifest(tmp_path):
    rows = load_manifest(make_clips(tmp_path))
    assert rows[0]["audio_path"] == str(tmp_path / "a.wav")


def test_failed_clip_is_kept_and_scored_as_all_deletions(tmp_path):
    results = transcribe_rows(load_manifest(make_clips(tmp_path)), fake_model)
    assert [r["status"] for r in results][:2] == ["ok", "ok"]
    assert "No sound detected" in results[2]["status"]
    assert results[2]["hypothesis"] == ""


def test_summary_and_csv(tmp_path):
    results = transcribe_rows(load_manifest(make_clips(tmp_path)), fake_model)
    summary = write_outputs(results, tmp_path / "out" / "run1", "model: fake", by="accent")
    # a: 0/4, b: 4 S /4, s: 4 D /4 -> 8 / 12
    assert "ALL | 12 | 4 | 4 | 0 | 0.6667" in summary
    assert "accent=twi | 8 | 0 | 4 | 0 | 0.5000" in summary
    assert "FAILED s:" in summary
    with open(tmp_path / "out" / "run1.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["id"] for r in rows] == ["a", "b", "s"]
    assert (tmp_path / "out" / "run1.summary.txt").exists()


def test_missing_column_and_empty_reference_fail_loudly(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("id,reference\nx,hello\n", encoding="utf-8")
    with pytest.raises(ValueError, match="audio_path"):
        load_manifest(bad)
    bad.write_text("id,audio_path,reference\nx,a.wav,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty reference"):
        load_manifest(bad)


def test_cli_with_stub_model(tmp_path, capsys):
    main([str(make_clips(tmp_path)), "--model", "stub", "--out", str(tmp_path / "stub-run"), "--by", "domain"])
    out = capsys.readouterr().out
    assert "model: stub" in out
    assert "domain=clinical" in out
