"""What supply plans for past plan years would have cost on the demand and prices that followed.

Each past plan year is planned from the send-out, weather and prices before it, three ways: the
optimised plan on weather years replayed as recorded, the optimised plan on weather years moved along
their warming trend, and the rule of thumb on the recorded years. Each plan's commitments are then
costed on the year's actual residential plus commercial send-out and actual citygate prices.

ASSUMPTION: what has no history comes from the current plan year by plan-month index: supply terms,
capacity, overhaul jobs, surge states and efficiency programs. The programs come off the actual
demand as they come off the scenarios. The candidate weather models are those the current run's
forecast backtest passed.
ASSUMPTION: no storm surge is recorded in these years, so plans are costed on the no-surge state
only. They are still made with the surge states, as the current plan is.
ASSUMPTION: a month with no published citygate price takes a value interpolated from its neighbours.

As everywhere in the supply plan, the adjustments after the commitments see the whole year.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from citygate.core.contracts import Capacity, SupplyTerms, plan_months
from citygate.decision.optimisation import SolvedPlan, SupplyAssumptions, solve_supply_plan
from citygate.decision.planning import (
    OPTIMISED,
    RULE_OF_THUMB,
    assumptions_from_terms,
    citygate_prices_for_plan,
    rule_of_thumb_for,
)
from citygate.forecast.scenario_backtest import actual_monthly_sendout
from citygate.forecast.scenarios import DEFAULT_WEATHER_YEARS, build_demand_scenarios, select_weather_model

OPTIMISED_TRENDED = OPTIMISED + "_trended"
COLUMNS = (
    "plan_start", "strategy", "weather_years", "realised_cost_musd", "served_fraction", "filled_price_months",
    "relative_gap",
)


@dataclass(frozen=True)
class CurrentSystem:
    """What has no history, as the current plan year has it, by plan-month index."""

    terms: SupplyTerms
    capacity: Capacity
    demand_reduction_mmcf: np.ndarray  # (12,) taken off by the efficiency programs

    def planning_assumptions(self) -> SupplyAssumptions:
        return assumptions_from_terms(self.terms, self.capacity)

    def no_surge_assumptions(self) -> SupplyAssumptions:
        return assumptions_from_terms(self.terms, self.capacity.without_flood or self.capacity)

    def less_programs(self, demand_mmcf: np.ndarray) -> np.ndarray:
        return np.maximum(demand_mmcf - self.demand_reduction_mmcf, 0.0)


def plan_backtest(
    by_sector: pd.DataFrame,
    weather: pd.DataFrame,
    gas_monthly: pd.DataFrame,
    plan_starts: Sequence[date],
    candidates: list[str],
    system: CurrentSystem,
    weather_year_count: int = DEFAULT_WEATHER_YEARS,
    time_limit_seconds: float | None = None,
) -> pd.DataFrame:
    """One row per past plan year and strategy (``COLUMNS``).

    ``time_limit_seconds`` applies to each optimised fit, and ``relative_gap`` says how far from
    optimal the fit may be.
    """
    realised = system.no_surge_assumptions()
    rows = []
    for plan_start in plan_starts:
        months = plan_months(plan_start)
        plans = plan_past_year(
            by_sector, weather, gas_monthly, plan_start, candidates, system, weather_year_count, time_limit_seconds
        )
        actual_demand = system.less_programs(actual_monthly_sendout(by_sector, months))
        actual_price, filled_months = actual_prices(gas_monthly, months)
        for name, planned in plans.strategies.items():
            costed = solve_supply_plan(actual_demand, actual_price, realised, fixed=planned.commitments)
            outcome = costed.outcomes[0]
            rows.append((
                plan_start, name, plans.weather_years, outcome.total_cost_musd, outcome.served_fraction,
                filled_months, planned.relative_gap,
            ))
    return pd.DataFrame(rows, columns=list(COLUMNS))


@dataclass(frozen=True)
class PastYearPlans:
    """What would have been planned just before a past plan year began."""

    strategies: dict[str, SolvedPlan]
    weather_years: int  # how many the scenarios replayed; early plan years may have had fewer than asked


def plan_past_year(
    by_sector: pd.DataFrame,
    weather: pd.DataFrame,
    gas_monthly: pd.DataFrame,
    plan_start: date,
    candidates: list[str],
    system: CurrentSystem,
    weather_year_count: int = DEFAULT_WEATHER_YEARS,
    time_limit_seconds: float | None = None,
) -> PastYearPlans:
    """Each strategy's plan for the year starting ``plan_start``, from the data before it."""
    months = plan_months(plan_start)
    model_name = select_weather_model(by_sector, weather["hdd65"], plan_start, candidates)
    recorded, trended = (
        build_demand_scenarios(
            by_sector, weather, months, model_name, weather_year_count, trend_weather_years=trend
        )
        for trend in (False, True)
    )
    recorded_demand = system.less_programs(recorded.residential_mmcf + recorded.commercial_mmcf)
    trended_demand = system.less_programs(trended.residential_mmcf + trended.commercial_mmcf)
    prices = prices_known_before(gas_monthly, months)
    assumptions = system.planning_assumptions()

    def optimise(demand: np.ndarray) -> SolvedPlan:
        return solve_supply_plan(demand, prices, assumptions, time_limit_seconds=time_limit_seconds)

    rule = rule_of_thumb_for(recorded_demand, months, assumptions)
    strategies = {
        OPTIMISED: optimise(recorded_demand),
        OPTIMISED_TRENDED: optimise(trended_demand),
        RULE_OF_THUMB: solve_supply_plan(recorded_demand, prices, assumptions, fixed=rule),
    }
    return PastYearPlans(strategies, len(recorded.weather_years))


def prices_known_before(gas_monthly: pd.DataFrame, months: tuple[date, ...]) -> np.ndarray:
    """The prices a plan made just before ``months[0]`` would expect."""
    history = gas_monthly[pd.to_datetime(gas_monthly["month"]) < pd.Timestamp(months[0])]
    return citygate_prices_for_plan(history, months)


def actual_prices(gas_monthly: pd.DataFrame, months: tuple[date, ...]) -> tuple[np.ndarray, int]:
    """The citygate price of each month, and how many of them were interpolated for want of a published one."""
    published = gas_monthly.set_index(pd.DatetimeIndex(pd.to_datetime(gas_monthly["month"])))["citygate_price"]
    wanted = pd.DatetimeIndex(pd.to_datetime(list(months)))
    filled = published.sort_index().interpolate(limit_area="inside")
    return filled.reindex(wanted).to_numpy(), int(published.reindex(wanted).isna().sum())
