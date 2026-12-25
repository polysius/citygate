"""Demand scenarios: weather years mapped onto the plan year, tested against a year that already happened."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.core.contracts import plan_months
from citygate.forecast.scenarios import (
    build_demand_scenarios,
    complete_weather_years,
    historical_date,
    plan_days,
    select_weather_model,
    weather_candidates,
)
from citygate.forecast.train import build_forecast

PLAN_2024 = date(2024, 9, 1)


def test_plan_days_run_from_the_first_day_to_the_last_day_of_the_plan_year():
    days = plan_days(plan_months(date(2026, 9, 1)))
    assert (days[0], days[-1], len(days)) == (pd.Timestamp("2026-09-01"), pd.Timestamp("2027-08-31"), 365)


def test_a_plan_day_takes_its_weather_from_the_same_calendar_day_of_the_weather_year():
    start = date(2026, 9, 1)
    assert historical_date(pd.Timestamp("2026-10-15"), 2010, start) == pd.Timestamp("2010-10-15")
    assert historical_date(pd.Timestamp("2027-01-15"), 2010, start) == pd.Timestamp("2011-01-15")


def test_february_29_is_dropped_from_a_leap_weather_year_and_filled_in_a_leap_plan_year():
    # the plan year has no Feb 29, so a leap weather year (Feb 2020) loses its leap day
    assert historical_date(pd.Timestamp("2027-02-28"), 2019, date(2026, 9, 1)) == pd.Timestamp("2020-02-28")
    assert historical_date(pd.Timestamp("2027-03-01"), 2019, date(2026, 9, 1)) == pd.Timestamp("2020-03-01")
    # a leap plan year (Feb 2028) borrowing from a non-leap weather year reuses Feb 28, from a leap one uses Feb 29
    assert historical_date(pd.Timestamp("2028-02-29"), 2020, date(2027, 9, 1)) == pd.Timestamp("2021-02-28")
    assert historical_date(pd.Timestamp("2028-02-29"), 2019, date(2027, 9, 1)) == pd.Timestamp("2020-02-29")


def test_every_scenario_covers_every_plan_day_even_for_leap_years(weather):
    months = plan_months(date(2027, 9, 1))  # contains 2028-02-29
    days = plan_days(months)
    assert len(days) == 366
    for year in complete_weather_years(weather["hdd65"], date(2027, 9, 1), 30):
        mapped = [historical_date(day, year, date(2027, 9, 1)) for day in days]
        assert not weather["hdd65"].reindex(mapped).isna().any()


def test_only_complete_weather_years_before_the_plan_year_are_used(weather):
    years = complete_weather_years(weather["hdd65"], date(2026, 9, 1), 30)
    assert years == list(range(1996, 2026))
    assert complete_weather_years(weather["hdd65"], PLAN_2024, 30)[-1] == 2023


@pytest.fixture(scope="module")
def gas_year_2024(by_sector, sendout, weather):
    """Scenarios for 2024-09..2025-08 built only from what was known on 2024-08-31, and what happened."""
    cutoff = pd.Timestamp(PLAN_2024)
    history = by_sector[by_sector.index < cutoff]
    known_weather = weather[weather.index < cutoff]
    forecast = build_forecast(sendout[sendout.index < cutoff], known_weather["hdd65"])
    months = plan_months(PLAN_2024)
    chosen = select_weather_model(history, known_weather["hdd65"], PLAN_2024, weather_candidates(forecast.backtest))
    scenarios = build_demand_scenarios(history, known_weather, months, chosen)
    year = by_sector[(by_sector.index >= cutoff) & (by_sector.index < cutoff + pd.DateOffset(years=1))]
    actual = {s: year[s].groupby(year.index.to_period("M")).sum().to_numpy() for s in year.columns}
    return scenarios, actual


def test_scenario_method_backtest_actual_months_fall_inside_the_scenario_range(gas_year_2024):
    scenarios, actual = gas_year_2024
    total = scenarios.residential_mmcf + scenarios.commercial_mmcf
    actual_total = actual["residential"] + actual["commercial"]
    inside = (actual_total >= total.min(axis=0)) & (actual_total <= total.max(axis=0))
    print(f"\nmodel={scenarios.model_name} windows={scenarios.window_years} months inside min..max: {inside.sum()}/12")
    assert inside.sum() >= 10


def test_scenario_method_backtest_winter_mean_is_within_15_percent_of_actual(gas_year_2024):
    scenarios, actual = gas_year_2024
    total = scenarios.residential_mmcf + scenarios.commercial_mmcf
    actual_total = actual["residential"] + actual["commercial"]
    error = total.mean(axis=0) / actual_total - 1
    winter = [3, 4, 5]  # December, January and February in a September start
    print(f"winter mean error Dec/Jan/Feb: {np.round(error[winter], 3)}; all months: {np.round(error, 3)}")
    assert np.abs(error[winter]).max() < 0.15


def test_scenarios_use_nothing_from_the_plan_year_or_later(by_sector, weather, gas_year_2024):
    scenarios, _ = gas_year_2024
    cutoff = pd.Timestamp(PLAN_2024)
    months = plan_months(PLAN_2024)
    only_past = build_demand_scenarios(
        by_sector[by_sector.index < cutoff], weather[weather.index < cutoff], months, scenarios.model_name
    )
    with_future = build_demand_scenarios(by_sector, weather, months, scenarios.model_name)
    np.testing.assert_allclose(only_past.residential_mmcf, with_future.residential_mmcf)
    np.testing.assert_allclose(only_past.commercial_mmcf, with_future.commercial_mmcf)
    assert only_past.weather_years == with_future.weather_years


def test_scenario_shape_follows_the_scenario_set_contract(gas_year_2024):
    scenarios, _ = gas_year_2024
    assert scenarios.residential_mmcf.shape == scenarios.commercial_mmcf.shape == (len(scenarios.weather_years), 12)
    assert (scenarios.residential_mmcf >= 0).all()
    winter, summer = scenarios.residential_mmcf[:, 3:6].mean(), scenarios.residential_mmcf[:, [0, 11]].mean()
    assert winter > 3 * summer  # heating drives the winter peak


def test_weather_candidates_are_judged_on_turning_weather_into_demand():
    """Scenarios hand the model a past year's temperatures, so missing the coming weather is no fault here."""
    backtest = pd.DataFrame({
        "model": ["seasonal_naive", "hdd_regression", "gbm_weather", "gbm"],
        "horizon_days": [7] * 4,
        "mase": [1.0, 1.1, 0.9, 0.3],
        "mase_known_weather": [1.0, 0.4, 1.2, 0.3],
    })
    assert weather_candidates(backtest) == ["hdd_regression"]
    with pytest.raises(ValueError, match="no weather-driven model"):
        select_weather_model(None, None, PLAN_2024, [])


def test_the_coldest_weather_year_gives_more_demand_than_the_warmest(by_sector, weather):
    """Ported from forecast-to-decision's 'colder weather years give higher winter demand'."""
    months = plan_months(date(2026, 9, 1))
    scenarios = build_demand_scenarios(by_sector, weather, months, "hdd_regression")
    cold_days = {
        year: weather["hdd65"][f"{year}-09-01":f"{year + 1}-08-31"].sum() for year in scenarios.weather_years
    }
    coldest, warmest = max(cold_days, key=cold_days.get), min(cold_days, key=cold_days.get)
    total = (scenarios.residential_mmcf + scenarios.commercial_mmcf).sum(axis=1)
    by_year = dict(zip(scenarios.weather_years, total, strict=True))
    assert by_year[coldest] > by_year[warmest]


def test_scenario_demand_adds_the_sectors_together(gas_year_2024):
    """Ported from forecast-to-decision's 'scenarios add the sectors together'."""
    scenarios, _ = gas_year_2024
    total = scenarios.residential_mmcf + scenarios.commercial_mmcf
    assert (total > scenarios.residential_mmcf).all() and (total > scenarios.commercial_mmcf).all()


def test_model_selection_never_reads_send_out_from_the_plan_year(by_sector, weather):
    """Ported from forecast-to-decision's 'choose_spec never reads the holdout'."""
    cutoff = pd.Timestamp(PLAN_2024)
    sabotaged = by_sector.copy()
    sabotaged.loc[sabotaged.index >= cutoff] = 1e9
    both = ["hdd_regression", "gbm_weather"]
    assert select_weather_model(by_sector, weather["hdd65"], PLAN_2024, both) == select_weather_model(
        sabotaged, weather["hdd65"], PLAN_2024, both
    )
