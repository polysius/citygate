"""The rolling-origin backtest: no leakage, and the champion earns its place on real data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from citygate.forecast.backtest import MONTHS_PER_REFIT, run_backtest
from citygate.forecast.models import HddRegression, SeasonalNaive
from citygate.forecast.promote import MIN_RELATIVE_IMPROVEMENT
from citygate.forecast.series import sendout_known_through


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

    def predict_path(self, sendout, hdd, origin, horizon):
        return self.inner.predict_path(sendout, hdd, origin, horizon)


@pytest.fixture(scope="module")
def spied(sendout, weather):
    log = []
    result = run_backtest(
        [lambda: FitSpy(SeasonalNaive(), log), lambda: FitSpy(HddRegression((5,)), log)], sendout, weather["hdd65"]
    )
    return result, log


def test_no_fold_trains_on_a_day_inside_its_test_window_or_purge_gap(spied, sendout):
    result, log = spied
    for (first, last, weather_last), fold in zip(log[: len(result.folds)], result.folds, strict=True):
        test_start = sendout.index[fold.test_start]
        purge_start = test_start - pd.Timedelta(days=fold.purge_size)
        assert first == sendout.index[0]
        assert last < purge_start, "the training slice reaches into the purge gap"
        assert weather_last == last, "the fitted weather must end with the training slice"
        # calibration residuals come from days the model never fitted on, and also before the gap
        assert sendout.index[fold.fit_end] == last
        assert sendout.index[fold.train_end] < purge_start


def test_the_month_ahead_models_are_refitted_on_recent_data_every_quarter(spied):
    """A model that stops at its fold's training slice is over a year stale by the fold's last months,
    so it misses changes in demand that a forecaster has seen by then."""
    result, log = spied
    months = result.months[result.months["model"] == "seasonal_naive"]["month"]
    refit_eves = [month - pd.Timedelta(days=1) for month in months.iloc[::MONTHS_PER_REFIT]]
    month_fits = log[len(result.folds) : len(result.folds) + len(refit_eves)]
    assert [last for _, last, _ in month_fits] == refit_eves
    assert [weather_last for _, _, weather_last in month_fits] == refit_eves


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
    """Ported from lstm-load-forecasting: with a pure cycle and trend, a naive miss is one week of trend
    for every week it looks back, counted from the last month end on or before the origin."""
    days = pd.date_range("2010-01-01", periods=3000)
    cycle = np.sin(np.arange(3000) * 2 * np.pi / 7)
    y = pd.Series(100 + cycle + 0.01 * np.arange(3000), index=days)
    result = run_backtest([SeasonalNaive], y, pd.Series(0.0, index=days))
    mase = result.scores.set_index("horizon_days")["mase"]
    targets = days[result.folds[0].test_start :]
    expected = {}
    for horizon in (1, 7, 30):
        known = sendout_known_through(targets - pd.Timedelta(days=horizon))
        expected[horizon] = np.ceil((targets - known).days / 7).to_numpy().mean()
    assert mase.to_dict() == pytest.approx(expected, abs=1e-6)


def test_the_mase_scale_comes_from_each_folds_training_slice_only(spied, sendout):
    """Ported from lstm-load-forecasting's 'scaler fit on train only': the MASE denominator sees no later day."""
    from citygate.forecast.metrics import mase_scale

    result, _ = spied
    for fold in result.folds:
        scales = result.predictions[result.predictions["fold"] == fold.fold_id]["scale"].unique()
        assert len(scales) == 1
        assert scales[0] == pytest.approx(mase_scale(sendout.to_numpy()[: fold.fit_end + 1], 7))


def test_a_forecast_is_scored_without_weather_from_after_its_origin(sendout, weather):
    """A heatwave or cold snap after the origin is unknowable, so it must not move the forecast."""
    hdd = weather["hdd65"]
    last_fold_only = hdd.copy()
    last_fold_only[sendout.index[-180] : sendout.index[-1]] += 40.0
    factory = lambda: HddRegression((5,))  # noqa: E731
    honest = run_backtest([factory], sendout, hdd)
    tampered = run_backtest([factory], sendout, last_fold_only)
    pd.testing.assert_series_equal(honest.predictions["point"], tampered.predictions["point"])
    pd.testing.assert_series_equal(honest.scores["mase"], tampered.scores["mase"])
    assert (tampered.scores["mase_known_weather"] > honest.scores["mase_known_weather"]).all()


def test_a_month_ahead_forecast_does_not_read_the_weather_of_the_month(sendout, weather):
    hdd = weather["hdd65"]
    last_month = sendout.index[-1].replace(day=1)
    colder = hdd.copy()
    colder[last_month:] += 40.0
    factory = lambda: HddRegression((5,))  # noqa: E731
    honest = run_backtest([factory], sendout, hdd)
    tampered = run_backtest([factory], sendout, colder)
    pd.testing.assert_frame_equal(honest.months, tampered.months)


def test_the_known_weather_diagnostic_shows_how_much_skill_was_borrowed_from_the_future(sendout, weather):
    scores = run_backtest([lambda: HddRegression((5,))], sendout, weather["hdd65"]).scores.set_index("horizon_days")
    assert (scores["mase"] > 1.5 * scores["mase_known_weather"]).all()


def test_the_month_ahead_score_compares_summed_forecasts_with_the_published_monthly_totals(sendout, real_gold_frames):
    """Each month is forecast whole from the eve of its first day, as a first-of-month nomination would be."""
    result = run_backtest([SeasonalNaive], sendout, pd.Series(0.0, index=sendout.index))
    gas = real_gold_frames["fct_gas_monthly"]
    eia = pd.Series(
        (gas["residential_mmcf"] + gas["commercial_mmcf"]).to_numpy(), index=pd.to_datetime(gas["month"])
    )
    first_test_day = sendout.index[result.folds[0].test_start]
    months = eia[(eia.index >= first_test_day) & (eia.index <= sendout.index[-1])]
    errors = []
    for start, total in months.items():
        days = pd.date_range(start, start + pd.offsets.MonthEnd(0))
        eve = start - pd.Timedelta(days=1)
        forecast = SeasonalNaive().predict_path(sendout, sendout, eve, len(days)).sum()
        errors.append(abs(forecast - total) / total)
    assert len(months) >= 34
    assert result.scores["month_ahead_mape"].to_numpy() == pytest.approx(np.full(3, np.mean(errors)))


class TenPercentHigh:
    """Forecasts every day at 110 percent of its true send-out."""

    name = "ten_percent_high"

    def __init__(self, sendout):
        self.truth = sendout

    def fit(self, sendout, hdd):
        return self

    def predict_batch(self, sendout, hdd, origins, step):
        return 1.1 * self.truth.reindex(origins + pd.Timedelta(days=step)).to_numpy()

    def predict_path(self, sendout, hdd, origin, horizon):
        return 1.1 * self.truth.reindex(pd.date_range(origin + pd.Timedelta(days=1), periods=horizon)).to_numpy()


def test_the_month_ahead_bias_is_positive_for_a_model_that_forecasts_high(sendout):
    scores = run_backtest([lambda: TenPercentHigh(sendout)], sendout, pd.Series(0.0, index=sendout.index)).scores

    assert scores["month_ahead_bias"].to_numpy() == pytest.approx(np.full(len(scores), 0.1))
    assert scores["month_ahead_mape"].to_numpy() == pytest.approx(np.full(len(scores), 0.1))
