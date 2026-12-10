"""Golden values were produced by statsmodels 0.15.0 and scipy for the source repo's tests."""

import math

import numpy as np
import pytest

from citygate.recsys.stats import (
    assign_arms,
    compare_means,
    compare_proportions,
    minimum_detectable_lift,
    repeat_experiment,
    sample_ratio_mismatch_p_value,
    sample_size_per_arm,
)

TOLERANCE, ROOT_TOLERANCE = 1e-6, 1e-4


def arm(hits: int, n: int) -> list[bool]:
    return [user < hits for user in range(n)]


def test_sample_size_matches_statsmodels():
    assert sample_size_per_arm(0.10, 0.02, 0.05, 0.8) == 3835
    assert sample_size_per_arm(0.05, 0.01, 0.05, 0.9) == 10901
    assert sample_size_per_arm(0.2, 0.05, 0.01, 0.8) == 1625


def test_minimum_detectable_lift_matches_statsmodels():
    assert minimum_detectable_lift(0.10, 5000, 0.05, 0.8) == pytest.approx(0.017427859652555278, abs=ROOT_TOLERANCE)
    assert minimum_detectable_lift(0.3, 800, 0.01, 0.9) == pytest.approx(0.09154422999262368, abs=ROOT_TOLERANCE)


def test_minimum_detectable_lift_is_the_inverse_of_sample_size():
    n = sample_size_per_arm(0.10, 0.02, 0.05, 0.8)
    assert minimum_detectable_lift(0.10, n, 0.05, 0.8) == pytest.approx(0.02, abs=1e-3)


def test_minimum_detectable_lift_rejects_a_sample_too_small_for_any_lift():
    with pytest.raises(ValueError):
        minimum_detectable_lift(0.99, 5, 0.05, 0.8)


def test_assignment_has_the_exact_share_and_is_reproducible():
    first = assign_arms(1_000, 0.3, 1)
    assert first.sum() == 300
    assert (first == assign_arms(1_000, 0.3, 1)).all()
    assert (first != assign_arms(1_000, 0.3, 2)).any()


def test_sample_ratio_mismatch_flags_a_skewed_split_only():
    assert sample_ratio_mismatch_p_value(5_020, 4_980, 0.5) == pytest.approx(0.6891565167793516, abs=TOLERANCE)
    assert sample_ratio_mismatch_p_value(4_500, 5_500, 0.5) == pytest.approx(1.5239706048320995e-23, abs=1e-30)
    assert sample_ratio_mismatch_p_value(2_750, 2_250, 0.5) == pytest.approx(1.537459794428033e-12, abs=1e-18)


def test_compare_proportions_matches_statsmodels_on_small_arms():
    r = compare_proportions(arm(12, 80), arm(21, 90), 0.05)
    assert r.rate_control == pytest.approx(0.15)
    assert r.rate_treatment == pytest.approx(0.23333333333333334)
    assert r.difference == pytest.approx(0.08333333333333334)
    assert r.difference_ci == pytest.approx((-0.037243277552849174, 0.1986419165531229), abs=TOLERANCE)
    assert r.relative_lift == pytest.approx(0.5555555555555556)
    assert r.relative_lift_ci == pytest.approx((-0.16859305624191867, 1.9542890255087433), abs=ROOT_TOLERANCE)
    assert r.p_value == pytest.approx(0.17032107567750698, abs=TOLERANCE)


def test_compare_proportions_survives_counts_that_broke_the_score_interval():
    r = compare_proportions(arm(148, 4447), arm(183, 4448), 0.05)
    assert r.difference_ci == pytest.approx((-1.747164545660637e-05, 0.01578713280381004), abs=TOLERANCE)
    assert r.relative_lift == pytest.approx(0.23620849941668287, abs=TOLERANCE)
    assert r.relative_lift_ci == pytest.approx((-0.00016822502857305466, 0.5286118894059939), abs=ROOT_TOLERANCE)
    assert r.p_value == pytest.approx(0.050169713905633725, abs=TOLERANCE)
    assert r.difference_ci[0] < r.difference < r.difference_ci[1]


def test_compare_proportions_handles_a_control_with_no_hits():
    zeros = arm(0, 500)
    with_lift = compare_proportions(zeros, arm(25, 500), 0.05)
    nothing = compare_proportions(zeros, zeros, 0.05)
    assert math.isnan(with_lift.relative_lift) and math.isnan(with_lift.relative_lift_ci[0])
    assert with_lift.difference_ci == pytest.approx((0.03236085297296876, 0.07276816117154761), abs=TOLERANCE)
    assert with_lift.p_value == pytest.approx(4.1120338951105705e-07, abs=1e-12)
    assert nothing.p_value == 1.0
    strict = compare_proportions(zeros, arm(25, 500), 0.01)
    assert strict.difference_ci == pytest.approx((0.026315308681219358, 0.08152112820374981), abs=TOLERANCE)


def test_compare_proportions_with_equal_arms_centers_the_intervals():
    r = compare_proportions(arm(30, 60), arm(30, 60), 0.05)
    assert r.difference_ci == pytest.approx((-0.17345295059769072, 0.17345295059769072), abs=TOLERANCE)
    assert r.relative_lift_ci == pytest.approx((-0.3041346065175823, 0.43705953675261267), abs=ROOT_TOLERANCE)
    assert r.p_value == pytest.approx(1.0)


def test_compare_means_matches_scipy_welch_test():
    control = [1.2, 0.5, 2.3, 1.9, 0.7, 1.1, 3.0, 0.2]
    treatment = [1.8, 2.9, 0.4, 3.5, 2.2, 1.7, 4.1, 0.9, 2.6, 3.3]
    r = compare_means(control, treatment, 0.05)
    assert r.mean_control == pytest.approx(1.3624999999999998)
    assert r.difference == pytest.approx(0.9775000000000005)
    assert r.difference_ci == pytest.approx((-0.0876878585374401, 2.042687858537441), abs=TOLERANCE)
    assert r.p_value == pytest.approx(0.06951115594475026, abs=TOLERANCE)
    strict = compare_means(control, treatment, 0.01)
    assert strict.difference_ci == pytest.approx((-0.49023589488609587, 2.445235894886097), abs=TOLERANCE)


def test_a_a_test_flags_about_alpha_of_the_runs():
    outcome = np.arange(4_000) % 10 == 0  # a deterministic stand-in for a 10% hit rate
    r = repeat_experiment(outcome, outcome, 0.5, 0.05, 300, 0)
    assert 0.02 < r.significant_share < 0.09
    assert abs(r.mean_difference) < 0.01
    assert r.difference_sd > 0
