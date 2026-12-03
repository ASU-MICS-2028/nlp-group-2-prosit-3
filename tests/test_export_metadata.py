"""Tests for data.export_metadata on a tiny local parquet file (no network)."""

import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")

from data.export_metadata import read_metadata  # noqa: E402


def test_reads_only_text_columns_and_tags_source(tmp_path):
    table = pa.table({
        "audio_id": ["a/1", "a/2"],
        "transcript": ["take two tablets", "rickets in growing children"],
        "accent": ["setswana", "akan"],
        "domain": ["clinical", "general"],
        "duration": [4.1, 3.0],
        "audio": [{"bytes": b"RIFF", "path": "x.wav"}, {"bytes": b"RIFF", "path": "y.wav"}],
    })
    path = tmp_path / "dev-00000-of-00006.parquet"
    pq.write_table(table, path)

    rows = read_metadata(path, "data/dev-00000-of-00006.parquet")

    assert len(rows) == 2
    assert "audio" not in rows[0]
    assert rows[0]["audio_id"] == "a/1"
    assert {row["source_file"] for row in rows} == {"data/dev-00000-of-00006.parquet"}


def test_missing_column_fails(tmp_path):
    path = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"audio_id": ["a/1"]}), path)
    with pytest.raises(ValueError, match="missing columns"):
        read_metadata(path, "bad.parquet")
