import math

import pytest

from citygate.recsys.holdout_design import compare_holdouts


def compare(one_ins, *, offered_rate=0.2, holdout_rate=0.1):
    return compare_holdouts(
        one_ins, customers=1_000, offered_rate=offered_rate, holdout_rate=holdout_rate,
        reduction_mmcf=40.0, offered_share=0.8,
    )


def test_the_holdout_and_its_own_enrolments_follow_the_share():
    half, tenth = compare((2, 10))

    assert (half.holdout_customers, half.holdout_enrolments) == (500, pytest.approx(50))
    assert (tenth.holdout_customers, tenth.holdout_enrolments) == (100, pytest.approx(10))


def test_the_error_is_the_two_sample_binomial_one_relative_to_the_uptake():
    half, tenth = compare((2, 10))

    # Variances 0.1 x 0.9 / n_holdout and 0.2 x 0.8 / n_offered, over an uptake of 0.1.
    assert half.relative_standard_error == pytest.approx(math.sqrt(0.09 / 500 + 0.16 / 500) / 0.1)
    assert tenth.relative_standard_error == pytest.approx(math.sqrt(0.09 / 100 + 0.16 / 900) / 0.1)
    assert tenth.relative_standard_error > half.relative_standard_error


def test_the_forgone_reduction_grows_with_the_share_held_out():
    half, fifth, tenth = compare((2, 5, 10))

    # 40 MMcf removed by showing 80% of customers offers is 50 MMcf for everyone.
    assert half.forgone_reduction_mmcf == pytest.approx(25.0)
    assert fifth.forgone_reduction_mmcf == pytest.approx(10.0)
    assert tenth.forgone_reduction_mmcf == pytest.approx(5.0)


def test_offers_that_cause_nothing_cannot_be_measured():
    (design,) = compare((5,), offered_rate=0.1, holdout_rate=0.1)

    assert design.relative_standard_error == math.inf


def test_a_holdout_of_everyone_is_refused():
    with pytest.raises(ValueError, match="no customer to show offers to"):
        compare_holdouts(
            [1], customers=100, offered_rate=0.1, holdout_rate=0.05, reduction_mmcf=10.0, offered_share=0.8,
        )
