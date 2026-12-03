import random

import pytest

from data.select_subset import PILOT_AUDIO_ID, select_rows


def make_rows(count=25):
    return [
        {
            "audio_id": f"clip-{index}",
            "source_file": "data/dev-00000-of-00006.parquet",
            "accent": "setswana",
            "domain": "clinical",
            "duration": "4.1",
            "transcript": f"reference {index}",
        }
        for index in range(count)
    ]


def ids(rows):
    return [row["audio_id"] for row in rows]


def test_selection_is_repeatable_and_excludes_pilot():
    rows = make_rows()
    rows[0]["audio_id"] = PILOT_AUDIO_ID
    first = select_rows(rows, 20, 42)
    second = select_rows(rows, 20, 42)
    assert ids(first) == ids(second)
    assert PILOT_AUDIO_ID not in set(ids(first))


def test_row_order_does_not_change_selection():
    rows = make_rows()
    shuffled = rows[:]
    random.Random(0).shuffle(shuffled)
    assert ids(select_rows(rows, 10, 42)) == ids(select_rows(shuffled, 10, 42))


def test_different_seed_gives_different_selection():
    rows = make_rows()
    assert ids(select_rows(rows, 10, 42)) != ids(select_rows(rows, 10, 7))


def test_selection_filters_domain_accent_and_empty_transcripts():
    rows = make_rows()
    rows[0]["domain"] = "general"
    rows[1]["accent"] = "akan"
    rows[2]["transcript"] = "  "
    selected = select_rows(rows, 22, 42)
    assert {"clip-0", "clip-1", "clip-2"}.isdisjoint(ids(selected))


def test_too_few_eligible_rows_fails_clearly():
    with pytest.raises(ValueError, match="found only 19 eligible rows"):
        select_rows(make_rows(19), 20, 42)


def test_duplicate_audio_id_fails_clearly():
    rows = make_rows()
    rows[1]["audio_id"] = rows[0]["audio_id"]
    with pytest.raises(ValueError, match="Duplicate audio_id"):
        select_rows(rows, 20, 42)
