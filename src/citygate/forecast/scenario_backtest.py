"""What the demand scenarios would have said before past plan years, against the send-out that followed.

Every past plan year is planned as the current one is: the weather model is chosen and fitted on the
days before it, and the latest weather years before it are replayed, as recorded or moved along a warming
trend fitted to the weather years before it.
ASSUMPTION: the candidate models are those the current run's forecast backtest passed, which was
not known in the past years.

The same fitted models are also given each plan year's actual weather. What is left of the bias then
is the model's, and the rest comes from the weather years replayed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from citygate.core.contracts import plan_months
from citygate.forecast.scenarios import (
    build_demand_scenarios,
    fit_sector_models,
    monthly_demand,
    plan_days,
    select_weather_model,
)
from citygate.forecast.series import SECTORS, total_sendout

PAST_PLAN_YEARS = 11
WINTER_MONTHS = (12, 1, 2)


@dataclass(frozen=True)
class ScenarioBias:
    """Signed mean monthly errors against actual send-out; positive means too much demand."""

    bias: float
    winter_bias: float
    actual_weather_bias: float
    first_plan_start: date
    last_plan_start: date
    plan_years: int
    fewest_weather_years: int  # early plan years may have had fewer complete years than the window


def past_plan_starts(plan_start: date, count: int = PAST_PLAN_YEARS) -> list[date]:
    """The first day of each of the ``count`` plan years before the one starting on ``plan_start``."""
    return [plan_start.replace(year=plan_start.year - back) for back in range(count, 0, -1)]


def actual_monthly_sendout(by_sector: pd.DataFrame, months: tuple[date, ...]) -> np.ndarray:
    """The send-out of all sectors in each plan month, in MMcf."""
    days = plan_days(months)
    daily = total_sendout(by_sector).reindex(days)
    if daily.isna().any():
        raise ValueError(f"send-out does not cover the plan year starting {months[0]}")
    return daily.groupby(days.to_period("M")).sum().to_numpy()


def scenario_backtest(
    by_sector: pd.DataFrame, weather: pd.DataFrame, plan_starts: Sequence[date],
    weather_year_counts: Sequence[int], candidates: list[str], trend_settings: Sequence[bool] = (False,),
) -> pd.DataFrame:
    """One row per window, trend setting, past plan year and month: the scenario mean and the actual send-out in MMcf.

    ``trend_settings`` says whether to move the replayed years along the warming trend. See build_demand_scenarios.
    """
    rows = []
    for plan_start in plan_starts:
        months = plan_months(plan_start)
        actual = actual_monthly_sendout(by_sector, months)

        model_name = select_weather_model(by_sector, weather["hdd65"], plan_start, candidates)
        models = fit_sector_models(by_sector, weather["hdd65"], plan_start, model_name)
        given_actual_weather = sum(monthly_demand(models[sector], months, weather["hdd65"]) for sector in SECTORS)
        for trended in trend_settings:
            # One build at the widest window serves every window: a shorter one is its latest years.
            scenarios = build_demand_scenarios(
                by_sector, weather, months, model_name, weather_year_count=max(weather_year_counts),
                trend_weather_years=trended,
            )
            totals = scenarios.residential_mmcf + scenarios.commercial_mmcf
            for count in weather_year_counts:
                replayed = totals[-count:]
                rows.append(pd.DataFrame({
                    "weather_year_count": count,
                    "trended": trended,
                    "plan_start": plan_start,
                    "month": list(months),
                    "replayed_years": len(replayed),
                    "scenario_mean_mmcf": replayed.mean(axis=0),
                    "actual_weather_mmcf": given_actual_weather,
                    "actual_mmcf": actual,
                }))
    return pd.concat(rows, ignore_index=True)


def scenario_bias(backtest: pd.DataFrame, weather_year_count: int, trended: bool = False) -> ScenarioBias:
    """The bias of one window and trend setting of ``scenario_backtest``."""
    rows = backtest[(backtest["weather_year_count"] == weather_year_count) & (backtest["trended"] == trended)]
    error = rows["scenario_mean_mmcf"] / rows["actual_mmcf"] - 1
    winter = pd.to_datetime(rows["month"]).dt.month.isin(WINTER_MONTHS)
    return ScenarioBias(
        bias=float(error.mean()),
        winter_bias=float(error[winter].mean()),
        actual_weather_bias=float((rows["actual_weather_mmcf"] / rows["actual_mmcf"] - 1).mean()),
        first_plan_start=rows["plan_start"].min(),
        last_plan_start=rows["plan_start"].max(),
        plan_years=int(rows["plan_start"].nunique()),
        fewest_weather_years=int(rows["replayed_years"].min()),
    )
