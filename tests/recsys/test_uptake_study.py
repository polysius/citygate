from pathlib import Path

import pytest

from citygate.recsys import uptake_study
from citygate.recsys.uptake_study import (
    SeedResult,
    recorded_uptake_check_markdown,
    summarise,
    uptake_check_sentences,
)


def test_summary_holds_the_mean_gap_and_how_it_spreads():
    # Gaps of -0.2, 0.0 and -0.1 points: mean -0.1, standard deviation 0.1.
    study = summarise([SeedResult(1, 0.010, 0.012), SeedResult(2, 0.010, 0.010), SeedResult(3, 0.010, 0.011)])
    assert (study.seeds, study.seeds_below) == (3, 2)
    assert study.mean_truth == pytest.approx(0.011)
    assert study.gap_spread == pytest.approx(0.001)
    assert study.gap_standard_error == pytest.approx(0.001 / 3**0.5)


def test_one_seed_has_no_spread_to_report():
    with pytest.raises(ValueError, match="two seeds"):
        summarise([SeedResult(1, 0.01, 0.01)])


def test_a_gap_within_two_standard_errors_is_not_called_a_lean():
    study = summarise([SeedResult(1, 0.008, 0.010), SeedResult(2, 0.012, 0.010), SeedResult(3, 0.009, 0.010)])
    assert "do not show that the estimate leans" in uptake_check_sentences(study)


def test_a_gap_beyond_two_standard_errors_is_called_a_lean():
    study = summarise([SeedResult(1, 0.008, 0.010), SeedResult(2, 0.0081, 0.010), SeedResult(3, 0.0079, 0.010)])
    text = uptake_check_sentences(study)
    assert "20.0% below" in text and "leans low" in text


def test_the_recorded_study_says_it_is_recorded_and_tests_the_estimator_on_unseen_worlds():
    text = recorded_uptake_check_markdown()
    assert "python -m citygate.recsys.uptake_study 1 100" in text
    assert "without running it again" in text
    assert "on the other 90 alone it was 3.5% below" in text


def test_the_recorded_paragraph_is_the_one_results_md_prints():
    results = (Path(__file__).parents[2] / "RESULTS.md").read_text()
    assert recorded_uptake_check_markdown() in results


def test_the_analysis_of_another_study_says_nothing_about_the_recorded_one(monkeypatch, capsys):
    monkeypatch.setattr(uptake_study, "study_seed", lambda seed: SeedResult(seed, 0.008 + seed * 1e-6, 0.010))

    uptake_study.main(11, 100)

    printed = capsys.readouterr().out
    assert "of the 90 worlds" in printed
    assert "uptake_study 1" not in printed
    assert "recorded in the code" not in printed
    assert "chosen while looking" not in printed
