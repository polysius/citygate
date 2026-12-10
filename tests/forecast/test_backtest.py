"""The rolling-origin backtest: no leakage, and the champion earns its place on real data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from citygate.forecast.backtest import run_backtest
from citygate.forecast.models import HddRegression, SeasonalNaive
from citygate.forecast.promote import MIN_RELATIVE_IMPROVEMENT


class FitSpy:
    """Wraps a model and records the last day of every slice it was fitted on."""

    fitted_through: list[pd.Timestamp]

    def __init__(self, inner, log):
        self.inner, self.name, self.log = inner, inner.name, log

    def fit(self, sendout, hdd):
        self.log.append((sendout.index[0], sendout.index[-1], hdd.index[-1]))
        self.inner.fit(sendout, hdd)
        return self

    def predict_batch(self, sendout, hdd, origins, step):
        return self.inner.predict_batch(sendout, hdd, origins, step)


@pytest.fixture(scope="module")
def spied(sendout, weather):
    log = []
    result = run_backtest(
        [lambda: FitSpy(SeasonalNaive(), log), lambda: FitSpy(HddRegression((5,)), log)], sendout, weather["hdd65"]
    )
    return result, log


def test_no_fold_trains_on_a_day_inside_its_test_window_or_purge_gap(spied, sendout):
    result, log = spied
    assert len(log) == 2 * len(result.folds)
    for (first, last, weather_last), fold in zip(log[: len(result.folds)], result.folds, strict=True):
        test_start = sendout.index[fold.test_start]
        purge_start = test_start - pd.Timedelta(days=fold.purge_size)
        assert first == sendout.index[0]
        assert last < purge_start, "the training slice reaches into the purge gap"
        assert weather_last == last, "the fitted weather must end with the training slice"
        # calibration residuals come from days the model never fitted on, and also before the gap
        assert sendout.index[fold.fit_end] == last
        assert sendout.index[fold.train_end] < purge_start


def test_the_backtest_covers_the_last_three_years_in_six_folds(spied, sendout):
    result, _ = spied
    assert len(result.folds) == 6
    assert sendout.index[result.folds[0].test_start] == sendout.index[-1] - pd.Timedelta(days=6 * 182 - 1)
    assert set(result.scores["horizon_days"]) == {1, 7, 30}
    assert (result.scores["folds"] == 6).all()


def test_predictions_cover_every_test_day_once_per_model_and_horizon(spied):
    result, _ = spied
    counts = result.predictions.groupby(["model", "horizon_days"]).size()
    assert (counts == 6 * 182).all()
    assert result.predictions["lower_80"].lt(result.predictions["upper_80"]).all()


def test_the_champion_beats_seasonal_naive_at_7_and_30_days(trained):
    forecast = trained.forecast
    mase = forecast.backtest.set_index(["model", "horizon_days"])["mase"]
    for horizon in (7, 30):
        assert mase[forecast.champion, horizon] < mase["seasonal_naive", horizon]


def test_the_champion_cleared_the_promotion_margin_over_seasonal_naive(trained):
    forecast = trained.forecast
    assert forecast.champion != "seasonal_naive"
    mean = forecast.backtest.groupby("model")["mase"].mean()
    assert mean[forecast.champion] < mean["seasonal_naive"] * (1 - MIN_RELATIVE_IMPROVEMENT)


def test_champion_80_percent_intervals_cover_between_70_and_90_percent_of_backtest_days(trained):
    forecast = trained.forecast
    champion = forecast.backtest[forecast.backtest["model"] == forecast.champion]
    assert champion["coverage_80"].between(0.70, 0.90).all(), champion[["horizon_days", "coverage_80"]]


def test_every_model_is_scored_at_every_horizon(trained):
    scores = trained.forecast.backtest
    assert set(scores["model"]) == {"seasonal_naive", "hdd_regression", "gbm_weather", "gbm"}
    assert len(scores) == 4 * 3
    assert np.isfinite(scores["mase"]).all()


def test_seasonal_naive_scores_exactly_one_on_a_weekly_cycle_plus_trend():
    """Ported from lstm-load-forecasting: with a pure cycle and trend, a naive miss is one week of trend."""
    days = pd.date_range("2010-01-01", periods=3000)
    cycle = np.sin(np.arange(3000) * 2 * np.pi / 7)
    y = pd.Series(100 + cycle + 0.01 * np.arange(3000), index=days)
    result = run_backtest([SeasonalNaive], y, pd.Series(0.0, index=days))
    mase = result.scores.set_index("horizon_days")["mase"]
    # a day-30 target copies the weekday 35 days back, five weeks of trend instead of one
    assert mase.to_dict() == pytest.approx({1: 1.0, 7: 1.0, 30: 5.0}, abs=1e-6)


def test_the_mase_scale_comes_from_each_folds_training_slice_only(spied, sendout):
    """Ported from lstm-load-forecasting's 'scaler fit on train only': the MASE denominator sees no later day."""
    from citygate.forecast.metrics import mase_scale

    result, _ = spied
    for fold in result.folds:
        scales = result.predictions[result.predictions["fold"] == fold.fold_id]["scale"].unique()
        assert len(scales) == 1
        assert scales[0] == pytest.approx(mase_scale(sendout.to_numpy()[: fold.fit_end + 1], 7))
