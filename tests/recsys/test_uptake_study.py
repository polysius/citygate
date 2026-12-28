import pytest

from citygate.recsys.uptake_study import SeedResult, summarise, uptake_check_sentences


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
    text = uptake_check_sentences()
    assert "python -m citygate.recsys.uptake_study 1 100" in text
    assert "without running it again" in text
    assert "on the other 90 alone it was 3.5% below" in text


def test_a_study_with_no_unseen_worlds_leaves_out_that_sentence():
    study = summarise([SeedResult(1, 0.008, 0.010), SeedResult(2, 0.012, 0.010), SeedResult(3, 0.009, 0.010)])
    assert "chosen while looking" not in uptake_check_sentences(study, unseen=None)
