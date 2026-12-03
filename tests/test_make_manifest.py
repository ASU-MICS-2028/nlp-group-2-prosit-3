"""Tests for manifest.make_manifest that need no downloads (PLAN D1)."""

import numpy as np
import pytest
import soundfile as sf

from evaluation.run_eval import load_manifest
from manifest.make_manifest import ClipRef, safe_filename, select_clips, write_manifest


def _ref(audio_id: str, accent: str = "setswana", domain: str = "clinical") -> ClipRef:
    return ClipRef(audio_id, f"text {audio_id}", accent, domain, 3.0, "data/dev-0.parquet", 0, 0)


REFS = [_ref(f"id{i:02d}") for i in range(30)] + [_ref("other", accent="yoruba"), _ref("gen", domain="general")]


def test_same_seed_same_clips():
    a = select_clips(REFS, "setswana", "clinical", set(), 5, seed=42)
    b = select_clips(list(reversed(REFS)), "setswana", "clinical", set(), 5, seed=42)
    assert [r.audio_id for r in a] == [r.audio_id for r in b]  # input order must not matter


def test_different_seed_different_clips():
    a = select_clips(REFS, "setswana", "clinical", set(), 5, seed=42)
    b = select_clips(REFS, "setswana", "clinical", set(), 5, seed=7)
    assert [r.audio_id for r in a] != [r.audio_id for r in b]


def test_filters_accent_domain_and_excluded():
    chosen = select_clips(REFS, "setswana", "clinical", {"id00"}, 29, seed=42)
    ids = {r.audio_id for r in chosen}
    assert "id00" not in ids and "other" not in ids and "gen" not in ids
    assert len(ids) == 29


def test_too_few_eligible_fails_loudly():
    with pytest.raises(ValueError, match="only 30 eligible"):
        select_clips(REFS, "setswana", "clinical", set(), 31, seed=42)


def test_safe_filename_has_no_slash():
    assert safe_filename("abc/def") == "abc__def.wav"


def test_manifest_is_readable_by_run_eval(tmp_path):
    (tmp_path / "clips").mkdir()
    sf.write(tmp_path / "clips" / "a__b.wav", np.zeros(16_000, dtype=np.float32), 16_000)
    write_manifest([{"id": "a/b", "audio_path": "clips/a__b.wav", "reference": "rickets in children",
                     "accent": "setswana", "domain": "clinical", "duration": "1.00"}], tmp_path / "manifest.csv")
    rows = load_manifest(tmp_path / "manifest.csv")
    assert rows[0]["audio_path"] == str(tmp_path / "clips" / "a__b.wav")  # resolved next to the manifest
