"""Tests for manifest.dev_train_duplicates on fake rows (no network)."""

import pytest

from manifest.dev_train_duplicates import find_duplicates, same_recording, summary


def row(audio_id, speaker="s1", accent="setswana", domain="clinical", duration=4.1, path=None, transcript="take two"):
    return {"audio_id": audio_id, "speaker_id": speaker, "accent": accent, "domain": domain,
            "duration": duration, "path": path or audio_id, "transcript": transcript}


def test_same_recording_needs_path_transcript_and_duration():
    assert same_recording(row("a"), row("a", speaker="other", accent="swahili"))
    assert not same_recording(row("a"), row("a", path="elsewhere"))
    assert not same_recording(row("a"), row("a", transcript="something else"))
    assert not same_recording(row("a"), row("a", duration=9.9))


def test_durations_read_from_csv_as_text_still_compare():
    assert same_recording(row("a", duration="4.1"), row("a", duration=4.1))


def test_finds_relabelled_duplicate_and_flags_test_clip():
    dev = [row("x"), row("y"), row("z")]
    train = [row("y", speaker="s9", accent="swahili"), row("q")]
    dupes = find_duplicates(dev, train, test_ids={"y"})
    assert len(dupes) == 1
    d = dupes[0]
    assert d["audio_id"] == "y" and d["in_d1_test"] and d["same_recording"]
    assert not d["same_speaker"]
    assert (d["dev_accent"], d["train_accent"]) == ("setswana", "swahili")


def test_no_shared_ids_gives_empty_list():
    assert find_duplicates([row("x")], [row("q")], test_ids=set()) == []


def test_duplicate_id_inside_train_fails():
    with pytest.raises(ValueError, match="twice in train"):
        find_duplicates([row("x")], [row("q"), row("q")], test_ids=set())


def test_summary_counts():
    dev = [row("a"), row("b"), row("c")]
    train = [row("a", speaker="s9", accent="swahili"), row("b"), row("c", domain="general")]
    lines = "\n".join(summary(find_duplicates(dev, train, {"a"}), len(dev), len(train)))
    assert "dev audio_ids also in train: 3" in lines
    assert "same speaker_id: 2" in lines
    assert "accent label differs: 1" in lines
    assert "domain label differs: 1" in lines
    assert "in the D1 test set (evidence/d1-manifest.csv): 1" in lines
    assert "setswana -> swahili: 1" in lines
