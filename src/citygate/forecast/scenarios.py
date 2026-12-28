"""Monthly demand scenarios for the plan year, one per historical weather year.

Ported from forecast-to-decision's ``weather_year_scenarios``, at daily grain. The planner does not
know the coming weather but has seen many winters. Each scenario asks what demand would be if one
past year's temperatures, day by day, repeated across the plan year. A weather-driven model turns
those temperatures into daily send-out per sector, and the days sum to plan months. Only send-out
and weather from before the plan year are used.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from citygate.core.memo import cache_by_content
from citygate.forecast.models import GradientBoosting, HddRegression, WeatherDriven
from citygate.forecast.series import SECTORS
from citygate.world.sendout import HDD_BASE_F

DEFAULT_WEATHER_YEARS = 30  # the same count forecast-to-decision uses
VALIDATION_MONTHS = 24
WEATHER_MODELS = {"hdd_regression": HddRegression, "gbm_weather": lambda: GradientBoosting(use_history=False)}


@dataclass(frozen=True)
class DemandScenarios:
    weather_years: tuple[int, ...]  # the calendar year in which each weather year starts
    residential_mmcf: np.ndarray  # (scenarios, 12)
    commercial_mmcf: np.ndarray  # (scenarios, 12)
    model_name: str
    window_years: dict[str, int | None]  # the training window chosen for each sector
    trend_f_per_year: float | None = None  # the warming trend applied to the weather years; None if as recorded


def weather_candidates(backtest: pd.DataFrame) -> list[str]:
    """Weather-driven models that turn weather into demand better than seasonal naive, which cannot see it.

    A scenario supplies the weather, so the test is the backtest's known-weather score. The headline
    MASE also charges a model for not knowing the coming weather, which no scenario asks of it.
    """
    error = backtest.groupby("model")["mase_known_weather"].mean()
    return [name for name in WEATHER_MODELS if name in error and error[name] < error.get("seasonal_naive", np.inf)]


def select_weather_model(
    by_sector: pd.DataFrame, hdd: pd.Series, plan_start: date, candidates: list[str],
    validation_months: int = VALIDATION_MONTHS,
) -> str:
    """The candidate whose monthly totals best match the last ``validation_months`` before the plan year.

    The daily backtest scores each day, but a scenario is a sum of days into months, so the choice is
    made on monthly error. Each candidate trains on days before the validation span and sees the
    real weather of that span, as forecast-to-decision's ``choose_spec`` does.
    """
    if not candidates:
        raise ValueError("no weather-driven model beat seasonal naive in the backtest")
    start = pd.Timestamp(plan_start)
    span_start = start - pd.DateOffset(months=validation_months)
    history = by_sector[by_sector.index < start]
    train, validation = history[history.index < span_start], history[history.index >= span_start]
    errors = {}
    for name in candidates:
        total_error = 0.0
        for sector in SECTORS:
            model = WEATHER_MODELS[name]().fit(train[sector], hdd.reindex(train.index))
            predicted = pd.Series(model.predict_weather(validation.index, hdd), index=validation.index)
            actual_monthly = validation[sector].groupby(validation.index.to_period("M")).sum()
            predicted_monthly = predicted.groupby(validation.index.to_period("M")).sum()
            total_error += float(((predicted_monthly - actual_monthly).abs() / actual_monthly).mean())
        errors[name] = total_error
    return min(errors, key=errors.get)


def plan_days(plan_months: tuple[date, ...]) -> pd.DatetimeIndex:
    last = plan_months[-1]
    return pd.date_range(plan_months[0], date(last.year, last.month, calendar.monthrange(last.year, last.month)[1]))


def historical_date(plan_day: pd.Timestamp, weather_year: int, plan_start: date) -> pd.Timestamp:
    """The date in ``weather_year`` that ``plan_day`` takes its weather from.

    A weather year starts in the plan's first month. A February 29 in the plan year takes February 28,
    and a February 29 in the weather year is never used, so every scenario covers every plan day.
    """
    year = weather_year + (plan_day.year - plan_start.year)
    day = min(plan_day.day, calendar.monthrange(year, plan_day.month)[1])
    return pd.Timestamp(year, plan_day.month, day)


def _weather_year_span(year: int, plan_start: date) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The first and last day of the weather year that starts in ``year``, in the plan's first month."""
    first = pd.Timestamp(year, plan_start.month, 1)
    return first, first + pd.DateOffset(years=1) - pd.Timedelta(days=1)


def complete_weather_years(daily: pd.Series, plan_start: date, count: int | None = None) -> list[int]:
    """The latest ``count`` weather years whose every day is in ``daily`` and before the plan year.

    All of them when ``count`` is None.
    """
    years = []
    for year in range(daily.index[0].year, plan_start.year):
        first, last = _weather_year_span(year, plan_start)
        if first >= daily.index[0] and last <= daily.index[-1] and last < pd.Timestamp(plan_start):
            years.append(year)
    return years if count is None else years[-count:]


def temperature_trend(tavg_f: pd.Series, plan_start: date) -> float:
    """Degrees F a year by which the weather years before the plan year have warmed.

    The slope of an ordinary least squares line through each complete weather year's mean daily temperature.
    It uses every such year, whatever window the scenarios replay, and nothing from the plan year on.
    """
    years = complete_weather_years(tavg_f, plan_start)
    if len(years) < 2:
        raise ValueError(f"a temperature trend needs two complete weather years before {plan_start}")
    means = []
    for year in years:
        first, last = _weather_year_span(year, plan_start)
        means.append(tavg_f[first:last].mean())
    return float(np.polyfit(years, means, deg=1)[0])


def build_demand_scenarios(
    by_sector: pd.DataFrame, weather_frame: pd.DataFrame, plan_months: tuple[date, ...], model_name: str,
    weather_year_count: int = DEFAULT_WEATHER_YEARS, temperature_shift_f: float = 0.0,
    trend_weather_years: bool = False,
) -> DemandScenarios:
    """Demand per scenario and plan month, from send-out and weather before ``plan_months[0]``.

    One scenario per weather year for the latest ``weather_year_count`` complete years, or for all of
    them when there are fewer.
    ``temperature_shift_f`` is a what-if knob: it is added to every scenario's daily temperatures
    (negative is colder) after they are mapped onto the plan year. The models are not refitted.
    ``trend_weather_years`` moves each weather year along the temperature trend to the plan year's climate, by
    the slope times the years between them, on top of any shift.
    """
    plan_start = plan_months[0]
    past_weather = weather_frame[weather_frame.index < pd.Timestamp(plan_start)]
    weather = past_weather["hdd65"]
    models = fit_sector_models(by_sector, weather, plan_start, model_name)
    windows = {sector: model.window_years for sector, model in models.items()}

    days = plan_days(plan_months)
    years = complete_weather_years(weather, plan_start, weather_year_count)
    trend = temperature_trend(past_weather["tavg_f"], plan_start) if trend_weather_years else None
    demand = {sector: np.zeros((len(years), len(plan_months))) for sector in SECTORS}
    for s, year in enumerate(years):
        mapped = [historical_date(day, year, plan_start) for day in days]
        warming_since_f = 0.0 if trend is None else trend * (plan_start.year - year)
        scenario_weather = _scenario_hdd(past_weather.reindex(mapped), days, temperature_shift_f + warming_since_f)
        for sector in SECTORS:
            demand[sector][s] = monthly_demand(models[sector], plan_months, scenario_weather)
    return DemandScenarios(tuple(years), demand["residential"], demand["commercial"], model_name, windows, trend)


@cache_by_content  # what-ifs and the scenario backtest ask again for the same fits
def fit_sector_models(
    by_sector: pd.DataFrame, hdd: pd.Series, plan_start: date, model_name: str
) -> dict[str, WeatherDriven]:
    """A model of each sector's daily send-out from weather, fitted on the days before ``plan_start``."""
    history = by_sector[by_sector.index < pd.Timestamp(plan_start)]
    return {
        sector: WEATHER_MODELS[model_name]().fit(history[sector], hdd.reindex(history.index)) for sector in SECTORS
    }


def monthly_demand(model: WeatherDriven, plan_months: tuple[date, ...], hdd: pd.Series) -> np.ndarray:
    """Demand in each plan month under the daily degree days ``hdd``, which must cover the plan year."""
    days = plan_days(plan_months)
    month_of_day = (days.year - plan_months[0].year) * 12 + days.month - plan_months[0].month
    daily = _daily_demand(model, days, hdd.reindex(days))
    return np.bincount(month_of_day, weights=daily, minlength=len(plan_months))


def _scenario_hdd(mapped: pd.DataFrame, days: pd.DatetimeIndex, shift_f: float) -> pd.Series:
    if shift_f == 0.0:
        return pd.Series(mapped["hdd65"].to_numpy(), index=days)
    hdd = (HDD_BASE_F - (mapped["tavg_f"].to_numpy() + shift_f)).clip(min=0.0)
    return pd.Series(hdd, index=days)


def _daily_demand(model: WeatherDriven, days: pd.DatetimeIndex, weather: pd.Series) -> np.ndarray:
    return np.clip(model.predict_weather(days, weather), 0.0, None)  # a fitted line can dip below zero in summer
