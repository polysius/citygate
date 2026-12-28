"""The forecasters: one protocol, no look-ahead, and the weather they are handed."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from citygate.forecast.models import (
    Forecaster,
    GradientBoosting,
    HddRegression,
    SeasonalNaive,
)
from citygate.forecast.series import known_weather, normal_hdd_by_day_of_year, sendout_by_sector
from citygate.forecast.train import MODEL_FACTORIES

ORIGIN = pd.Timestamp("2025-12-31")


@pytest.fixture(scope="module")
def recent(sendout, weather):
    """Ten years of send-out ending at the origin, and the weather over the same span plus a month."""
    history = sendout[sendout.index <= ORIGIN].iloc[-3650:]
    return history, weather["hdd65"][: ORIGIN + pd.Timedelta(days=40)]


def test_every_model_the_gate_considers_speaks_the_forecaster_protocol():
    assert all(isinstance(factory(), Forecaster) for factory in MODEL_FACTORIES.values())


def test_seasonal_naive_repeats_the_latest_same_weekday(recent):
    history, hdd = recent
    forecast = SeasonalNaive().predict_path(history, hdd, ORIGIN, 10)
    for step, value in enumerate(forecast, start=1):
        target = ORIGIN + pd.Timedelta(days=step)
        latest_same_weekday = target - pd.Timedelta(days=7 * -(-step // 7))
        assert latest_same_weekday <= ORIGIN
        assert value == history[latest_same_weekday]


@pytest.mark.parametrize("model", [SeasonalNaive(), HddRegression((5,)), GradientBoosting()], ids=lambda m: m.name)
def test_a_forecast_ignores_send_out_after_its_origin(recent, model):
    history, hdd = recent
    train = history[history.index <= ORIGIN - pd.Timedelta(days=60)]
    model.fit(train, hdd.reindex(train.index))
    after_origin = history.copy()
    after_origin[after_origin.index > ORIGIN - pd.Timedelta(days=30)] *= 100.0  # a future the model must not see
    origins = pd.DatetimeIndex([ORIGIN - pd.Timedelta(days=30)])
    honest = model.predict_batch(history, hdd, origins, 7)
    tampered = model.predict_batch(after_origin, hdd, origins, 7)
    assert honest == pytest.approx(tampered)


@pytest.mark.parametrize(
    "model",
    [SeasonalNaive(), HddRegression((5,)), GradientBoosting(use_history=False, windows=(5,)), GradientBoosting()],
    ids=lambda m: m.name,
)
def test_a_path_is_bit_for_bit_the_same_as_forecasting_one_day_at_a_time(recent, model):
    history, hdd = recent
    model.fit(history, hdd.reindex(history.index))
    single = pd.DatetimeIndex([ORIGIN])
    day_by_day = [model.predict_batch(history, hdd, single, step)[0] for step in range(1, 32)]
    np.testing.assert_array_equal(model.predict_path(history, hdd, ORIGIN, 31), day_by_day)


def test_the_hdd_regression_raises_demand_on_a_colder_day(recent):
    history, hdd = recent
    model = HddRegression((5,)).fit(history, hdd.reindex(history.index))
    january = pd.date_range("2026-01-05", periods=7)
    mild = model.predict_weather(january, pd.Series(10.0, index=january))
    cold = model.predict_weather(january, pd.Series(35.0, index=january))
    assert (cold > mild).all()


def test_the_hdd_regression_picks_a_window_from_history_alone(recent):
    history, hdd = recent
    model = HddRegression().fit(history, hdd.reindex(history.index))
    assert model.window_years in (3, 5, 8, 15)


def test_the_weather_only_gbm_never_forecasts_less_for_a_colder_day(recent):
    history, hdd = recent
    model = GradientBoosting(use_history=False, windows=(5,)).fit(history, hdd.reindex(history.index))
    days = pd.date_range("2026-01-05", periods=30)
    forecasts = [model.predict_weather(days, pd.Series(level, index=days)) for level in (0.0, 15.0, 30.0, 45.0)]
    assert all((colder >= milder - 1e-9).all() for milder, colder in itertools.pairwise(forecasts))


def test_weather_past_the_observed_series_is_the_day_of_year_normal(weather):
    hdd = weather["hdd65"][:"2026-08-31"]
    extended = known_weather(hdd, pd.Timestamp("2026-12-31"))
    normals = normal_hdd_by_day_of_year(hdd)
    assert extended[: hdd.index[-1]].equals(hdd)
    assert extended["2026-12-25"] == pytest.approx(normals[pd.Timestamp("2026-12-25").day_of_year])
    assert np.isfinite(extended).all()
    assert known_weather(hdd, hdd.index[-1]) is hdd


def test_hdd_regression_recovers_the_weather_coefficient():
    """Ported from forecast-to-decision's 'fit recovers the weather coefficient', at daily grain."""
    days = pd.date_range("2015-01-01", "2022-12-31")
    rng = np.random.default_rng(4)
    season = 30 - 28 * np.cos(2 * np.pi * (days.day_of_year - 20) / 365.25)
    hdd = pd.Series(np.clip(season + rng.normal(0, 4, len(days)), 0, None), index=days)
    sendout = 50 + 3.0 * hdd + rng.normal(0, 1, len(days))
    model = HddRegression((None,)).fit(sendout, hdd)
    january = pd.date_range("2023-01-09", periods=5)
    cold, mild = (model.predict_weather(january, pd.Series(level, index=january)) for level in (30.0, 20.0))
    assert (cold - mild) == pytest.approx(np.full(5, 30.0), abs=1.0)  # 10 more HDD at 3 MMcf each


def test_daily_send_out_with_a_missing_day_is_rejected():
    """Ported from forecast-to-decision's 'a gap in the months is rejected'."""
    rows = pd.DataFrame({
        "date": pd.to_datetime(["2020-01-01", "2020-01-03"] * 2),
        "sector": ["residential"] * 2 + ["commercial"] * 2,
        "mmcf": [1.0, 2.0, 3.0, 4.0],
    })
    with pytest.raises(ValueError, match="missing days"):
        sendout_by_sector(rows)
