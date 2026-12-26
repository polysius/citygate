"""Metrics, conformal widths, PSI, folds and the champion gate, on small controlled inputs."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from citygate.forecast.conformal import conformal_halfwidths
from citygate.forecast.drift import complete_heating_seasons, hdd_drift_psi, psi
from citygate.forecast.metrics import interval_coverage, mase, mase_scale
from citygate.forecast.promote import choose_champion, promotion_decision
from citygate.forecast.splits import generate_folds


def test_mase_scale_is_the_in_sample_seasonal_naive_error():
    y = np.array([1.0, 2.0, 3.0, 2.0, 3.0, 4.0])  # period 3: errors are all 1
    assert mase_scale(y, 3) == pytest.approx(1.0)
    assert mase(np.array([5.0]), np.array([4.0]), scale=2.0) == pytest.approx(0.5)


def test_mase_scale_rejects_a_series_with_no_variation():
    with pytest.raises(ValueError, match="no seasonal variation"):
        mase_scale(np.ones(20), 7)


def test_interval_coverage_counts_actuals_inside_the_bounds():
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    assert interval_coverage(actual, actual - 0.5, actual + 0.5) == 1.0
    assert interval_coverage(actual, actual + 0.5, actual + 1.0) == 0.0


def test_conformal_halfwidth_is_the_rank_quantile_per_step():
    residuals = np.column_stack([np.arange(1.0, 10.0), 10 * np.arange(1.0, 10.0)])  # n = 9
    widths = conformal_halfwidths(residuals, [0.8])
    assert widths[0.8].tolist() == [8.0, 80.0]  # ceil(10 * 0.8) = 8th smallest


def test_conformal_intervals_cover_their_level_on_exchangeable_errors():
    rng = np.random.default_rng(0)
    calibration, test = np.abs(rng.normal(size=(2000, 1))), np.abs(rng.normal(size=5000))
    width = conformal_halfwidths(calibration, [0.8])[0.8][0]
    assert np.mean(test <= width) == pytest.approx(0.8, abs=0.03)


def test_psi_is_near_zero_for_one_distribution_and_large_for_a_shifted_one():
    rng = np.random.default_rng(1)
    reference = rng.normal(20, 10, 5000)
    assert psi(reference, rng.normal(20, 10, 5000)) < 0.02
    assert psi(reference, rng.normal(35, 10, 5000)) > 1.0


def daily_hdd(start: str, end: str) -> pd.Series:
    """Noisy seasonal HDD: cold in January, none for most of the summer, the same climate every year."""
    days = pd.date_range(start, end)
    seasonal = 20 + 22 * np.cos(2 * np.pi * (days.day_of_year - 15) / 365.25)
    noise = np.random.default_rng(2).normal(0, 6, len(days))
    return pd.Series(np.clip(seasonal + noise, 0, None), index=days)


def test_heating_seasons_run_october_to_april_and_part_seasons_are_dropped():
    seasons = complete_heating_seasons(daily_hdd("2000-01-01", "2003-01-15"))
    assert [(s.index[0], s.index[-1]) for s in seasons] == [
        (pd.Timestamp("2000-10-01"), pd.Timestamp("2001-04-30")),
        (pd.Timestamp("2001-10-01"), pd.Timestamp("2002-04-30")),
    ]


def test_hdd_drift_is_small_in_an_unchanged_climate_and_large_after_a_cold_season():
    stable = daily_hdd("2000-01-01", "2020-12-31")
    colder = stable.copy()
    colder["2019-10-01":"2020-04-30"] += 12
    assert hdd_drift_psi(stable) < 0.1
    assert hdd_drift_psi(colder) > 0.25


def test_hdd_drift_ignores_a_summer_with_no_heating_days():
    stable = daily_hdd("2000-01-01", "2020-08-31")
    no_summer_heating = stable.copy()
    no_summer_heating["2020-05-01":] = 0.0
    assert hdd_drift_psi(no_summer_heating) == hdd_drift_psi(stable)


def test_hdd_drift_needs_two_complete_heating_seasons():
    with pytest.raises(ValueError, match="two complete heating seasons"):
        hdd_drift_psi(daily_hdd("2000-01-01", "2001-12-31"))


def test_folds_tile_the_end_of_the_series_with_a_purge_gap():
    folds = generate_folds(5000, n_folds=6, test_size=100, purge_size=30, calibration_size=365)
    assert [f.test_end - f.test_start for f in folds] == [100] * 6
    assert folds[-1].test_end == 5000
    assert all(a.test_end == b.test_start for a, b in itertools.pairwise(folds))
    for fold in folds:
        assert fold.test_start - fold.train_end - 1 == 30
        assert fold.calibration_start == fold.fit_end + 1
        assert fold.fit_end < fold.calibration_start <= fold.train_end < fold.test_start


def test_folds_refuse_a_series_too_short_to_fit():
    with pytest.raises(ValueError, match="would fit on"):
        generate_folds(1200, n_folds=6, test_size=182, purge_size=30, calibration_size=365)


def test_a_challenger_must_beat_the_champion_by_the_margin():
    close = promotion_decision("hdd", "naive", challenger_error=0.97, champion_error=1.0, min_improvement=0.05)
    clear = promotion_decision("hdd", "naive", challenger_error=0.90, champion_error=1.0, min_improvement=0.05)
    assert not close.promote
    assert clear.promote
    assert not promotion_decision("x", "y", float("nan"), 1.0).promote


def test_the_gate_walks_from_simplest_and_each_model_faces_the_current_champion():
    errors = {"naive": 1.0, "hdd": 0.6, "gbm": 0.58}  # gbm beats naive but not hdd by 5 percent
    champion, decisions = choose_champion(errors, ["naive", "hdd", "gbm"], min_improvement=0.05)
    assert champion == "hdd"
    assert [d.promote for d in decisions] == [True, False]
    assert choose_champion({"naive": 1.0, "hdd": 0.9, "gbm": 0.5}, ["naive", "hdd", "gbm"])[0] == "gbm"


# The tests below are ported from lstm-load-forecasting (test_splits, test_leakage, test_metrics,
# test_promotion) and adapted to daily folds with a calibration span.


def test_fit_spans_expand_and_test_windows_never_overlap_or_precede_training():
    folds = generate_folds(5000, n_folds=6, test_size=100, purge_size=30, calibration_size=365)
    assert all(a.fit_end < b.fit_end for a, b in itertools.pairwise(folds))
    assert all(a.test_end <= b.test_start for a, b in itertools.pairwise(folds))
    assert all(f.train_end < f.test_start for f in folds)


def test_mase_is_exactly_one_when_the_forecast_is_the_in_sample_seasonal_naive():
    y = np.sin(np.arange(60) * 2 * np.pi / 7) + 0.05 * np.arange(60)
    naive_forecast = y[:-7]
    assert mase(y[7:], naive_forecast, mase_scale(y, 7)) == pytest.approx(1.0)
    assert mase(y[7:], y[7:] + 0.1, mase_scale(y, 7)) < 1.0


def test_a_tie_does_not_promote_and_an_exact_margin_does_not_either():
    assert not promotion_decision("b", "a", 1.0, 1.0).promote
    assert not promotion_decision("b", "a", 0.95, 1.0, min_improvement=0.05).promote
    assert promotion_decision("b", "a", 0.949, 1.0, min_improvement=0.05).promote


def test_a_challenger_with_intervals_that_undercover_is_not_promoted():
    errors = {"naive": 1.0, "hdd": 0.40, "gbm_weather": 0.30, "gbm": 0.28}
    coverage = {"naive": 0.80, "hdd": 0.74, "gbm_weather": 0.61, "gbm": 0.75}
    champion, decisions = choose_champion(errors, list(errors), coverage_by_model=coverage)
    assert champion == "gbm"
    refused = next(d for d in decisions if d.challenger == "gbm_weather")
    assert not refused.promote and "cover" in refused.reason
