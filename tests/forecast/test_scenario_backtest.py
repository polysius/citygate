"""The scenario backtest on a made-up gas system whose past winters were colder than the plan years."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.forecast.scenario_backtest import past_plan_starts, scenario_backtest, scenario_bias

PLAN_STARTS = [date(2023, 9, 1), date(2024, 9, 1)]
WARMING_FROM = pd.Timestamp("2015-09-01")


@pytest.fixture(scope="module")
def warming_world():
    """Send-out that follows degree days exactly, with a fifth fewer degree days since September 2015."""
    days = pd.date_range("2000-01-01", "2025-08-31", freq="D")
    seasonal = 20 + 20 * np.cos(2 * np.pi * (days.day_of_year - 15) / 365.25)
    hdd = pd.Series(np.where(days >= WARMING_FROM, 0.8, 1.0) * seasonal, index=days, name="hdd65")
    by_sector = pd.DataFrame({"residential": 100 + 10 * hdd, "commercial": 50 + 5 * hdd})
    weather = pd.DataFrame({"tavg_f": 65 - hdd, "hdd65": hdd})
    return by_sector, weather


@pytest.fixture(scope="module")
def backtest(warming_world):
    by_sector, weather = warming_world
    return scenario_backtest(by_sector, weather, PLAN_STARTS, [20, 8], ["hdd_regression"])


def test_past_plan_years_end_with_the_one_before_the_plan():
    assert past_plan_starts(date(2026, 9, 1), 3) == [date(2023, 9, 1), date(2024, 9, 1), date(2025, 9, 1)]


def test_weather_years_colder_than_the_plan_years_give_a_positive_bias(backtest):
    measured = scenario_bias(backtest, 20)

    assert measured.bias > 0.05
    assert measured.winter_bias > 0.05
    assert measured.actual_weather_bias == pytest.approx(0, abs=0.01)
    assert (measured.first_plan_start, measured.last_plan_start) == (PLAN_STARTS[0], PLAN_STARTS[-1])


def test_a_window_holding_only_the_warm_years_has_almost_no_bias(backtest):
    assert scenario_bias(backtest, 8).bias == pytest.approx(0, abs=0.01)
    assert scenario_bias(backtest, 8).fewest_weather_years == 8


def test_demand_the_scenarios_fall_short_of_gives_a_negative_bias(warming_world):
    by_sector, weather = warming_world
    surprise = by_sector.copy()
    surprise.loc[surprise.index >= pd.Timestamp(PLAN_STARTS[-1])] *= 2

    low = scenario_backtest(surprise, weather, PLAN_STARTS[-1:], [8], ["hdd_regression"])

    assert scenario_bias(low, 8).bias < -0.4


def test_the_backtest_scores_each_window_with_and_without_the_trend(warming_world):
    by_sector, weather = warming_world
    both = scenario_backtest(
        by_sector, weather, PLAN_STARTS, [20, 8], ["hdd_regression"], trend_settings=[False, True]
    )

    for count in (20, 8):
        assert scenario_bias(both, count, trended=False) == scenario_bias(
            scenario_backtest(by_sector, weather, PLAN_STARTS, [20, 8], ["hdd_regression"]), count
        )
    # The older weather years of this world were colder, so moving them along the trend removes most of the bias.
    assert abs(scenario_bias(both, 20, trended=True).bias) < scenario_bias(both, 20).bias / 2
    assert scenario_bias(both, 20).plan_years == len(PLAN_STARTS)
