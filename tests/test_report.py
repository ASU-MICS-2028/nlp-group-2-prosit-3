"""WER report tests on two FAKE runs over the same 6 made-up clips. Expected numbers are worked out by hand."""

import pytest

from evaluation.report import build_report, load_runs, main, parse_run

HEADER = "id,reference,hypothesis,accent,domain\n"
CLIPS = [  # id, reference, accent, domain
    ("c1", "take two tablets daily", "twi", "clinical"),
    ("c2", "blood pressure is normal", "twi", "clinical"),
    ("c3", "the market opens at noon", "twi", "general"),
    ("c4", "patient has malaria", "yoruba", "clinical"),
    ("c5", "review on friday", "yoruba", "general"),
    ("c6", "start treatment today", "twi", "clinical"),
]
# Model A: perfect except c1 ("two" deleted, 1/4) and c4 (1 substitution, 1/3)
HYP_A = {
    "c1": "take tablets daily",
    "c2": "blood pressure is normal",
    "c3": "the market opens at noon",
    "c4": "patient has malaria fever",  # 1 insertion
    "c5": "review on friday",
    "c6": "start treatment today",
}
# Model B: worse everywhere except c4, where it is perfect
HYP_B = {
    "c1": "take two tablet daily",  # 1 S
    "c2": "blood pleasure is normal",  # 1 S
    "c3": "the market opens",  # 2 D
    "c4": "patient has malaria",  # 0
    "c5": "review friday",  # 1 D
    "c6": "status treatment today",  # 1 S
}


def write_run(tmp_path, name, hyps, clips=CLIPS):
    path = tmp_path / f"{name}.csv"
    body = "".join(f"{i},{ref},{hyps[i]},{acc},{dom}\n" for i, ref, acc, dom in clips)
    path.write_text(HEADER + body, encoding="utf-8")
    return path


@pytest.fixture
def runs(tmp_path):
    a = write_run(tmp_path, "a", HYP_A)
    b = write_run(tmp_path, "b", HYP_B)
    return load_runs([f"whisper={a}", f"rnn={b}"])


def test_main_table(runs):
    report = build_report(runs, ["whisper", "rnn"])
    # N = 4+4+5+3+3+3 = 22. A: 1 D + 1 I = 2 -> 0.0909. B: 3 S + 3 D = 6 -> 0.2727
    assert "| whisper | 6 | 0 | 22 | 0 | 1 | 1 | 0.0909 |" in report
    assert "| rnn | 6 | 0 | 22 | 3 | 3 | 0 | 0.2727 |" in report


def test_by_accent_and_domain_with_small_group_flag(runs):
    report = build_report(runs, ["whisper", "rnn"])
    # twi: c1,c2,c3,c6 N=16; A 1/16, B (1+1+2+1)/16. yoruba: c4,c5 N=6; A 1/6, B 1/6
    assert "| twi | 4 | 16 | 0.0625 | 0.3125 | fewer than 5 clips: do not compare |" in report
    assert "| yoruba | 2 | 6 | 0.1667 | 0.1667 | fewer than 5 clips: do not compare |" in report
    # clinical: c1,c2,c4,c6 N=14; A 2/14, B 3/14. general: c3,c5 N=8; A 0, B 3/8
    assert "| clinical | 4 | 14 | 0.1429 | 0.2143 |" in report
    assert "| general | 2 | 8 | 0.0000 | 0.3750 |" in report


def test_head_to_head(runs):
    report = build_report(runs, ["whisper", "rnn"])
    # A better on c2, c3, c5, c6 (4); B better on c4 (1); c1 both 1/4 (tie)
    assert "whisper has the lower clip WER on 4 of 6 clips." in report
    assert "rnn has the lower clip WER on 1 of 6 clips." in report
    assert "Same WER on 1 clips." in report


def test_hardest_clips_listed_first(runs):
    report = build_report(runs, ["whisper", "rnn"], k=1)
    whisper_part = report.split("**whisper**")[1].split("**rnn**")[0]
    assert "| c4 | yoruba | clinical | 0.33 |" in whisper_part  # 1/3 beats c1's 1/4
    rnn_part = report.split("**rnn**")[1]
    assert "| c3 |" in rnn_part  # 2/5 = 0.40 is rnn's worst


def test_different_clips_are_refused(tmp_path):
    a = write_run(tmp_path, "a", HYP_A)
    b = write_run(tmp_path, "b", HYP_B, clips=CLIPS[:5])
    with pytest.raises(ValueError, match="same clips"):
        load_runs([f"a={a}", f"b={b}"])


def test_different_reference_is_refused(tmp_path):
    a = write_run(tmp_path, "a", HYP_A)
    changed = [("c1", "take three tablets daily", "twi", "clinical"), *CLIPS[1:]]
    b = write_run(tmp_path, "b", HYP_B, clips=changed)
    with pytest.raises(ValueError, match="different reference"):
        load_runs([f"a={a}", f"b={b}"])


def test_duplicate_ids_and_labels_are_refused(tmp_path):
    a = write_run(tmp_path, "a", HYP_A, clips=[*CLIPS, CLIPS[0]])
    with pytest.raises(ValueError, match="duplicate"):
        load_runs([f"a={a}"])
    ok = write_run(tmp_path, "ok", HYP_A)
    with pytest.raises(ValueError, match="twice"):
        load_runs([f"x={ok}", f"x={ok}"])


def test_bad_run_spec():
    with pytest.raises(ValueError, match="LABEL=path"):
        parse_run("no-equals-sign.csv")


def test_one_model_and_status_column(tmp_path):
    path = tmp_path / "run.csv"
    path.write_text(
        "id,reference,hypothesis,accent,domain,status\n"
        "c1,take two tablets,,twi,clinical,No sound detected.\n"
        "c2,review on friday,review on friday,,general,ok\n",
        encoding="utf-8",
    )
    report = build_report(load_runs([f"only={path}"]), ["only"])
    assert "| only | 2 | 1 | 6 | 0 | 3 | 0 | 0.5000 |" in report  # failed clip = all deletions
    assert "| unknown | 1 |" in report  # missing accent is grouped, not dropped
    assert "only shown when exactly two models" in report


def test_cli_writes_file(tmp_path, capsys):
    a = write_run(tmp_path, "a", HYP_A)
    out = tmp_path / "out" / "report.md"
    main(["--run", f"whisper={a}", "--out", str(out)])
    assert out.read_text(encoding="utf-8") == capsys.readouterr().out


def test_cli_refuses_unfair_comparison_with_a_message(tmp_path, capsys):
    a = write_run(tmp_path, "a", HYP_A)
    b = write_run(tmp_path, "b", HYP_B, clips=CLIPS[:5])
    with pytest.raises(SystemExit):
        main(["--run", f"a={a}", "--run", f"b={b}"])
    assert "same clips" in capsys.readouterr().err
