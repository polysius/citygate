"""Read the figures several sections share out of one run's tables."""

from __future__ import annotations

from collections.abc import Mapping

import pandas as pd

from citygate.decision.planning import OPTIMISED
from citygate.results.fmt import month_name

# Differences smaller than these are solver noise, not a change in the plan.
SHARE_TOLERANCE = 1e-6
VOLUME_TOLERANCE_MMCF = 0.5
Tables = Mapping[str, pd.DataFrame]


def setting_label(variables: dict[str, str]) -> str:
    return ", ".join(f"{name}={value}" for name, value in variables.items())


def strategies_by_name(tables: Tables) -> pd.DataFrame:
    return tables["art_plan_strategies"].set_index("strategy")


def strategy_cost(tables: Tables, strategy: str) -> float:
    return float(strategies_by_name(tables).loc[strategy, "expected_cost_musd"])


def weather_year_count(tables: Tables) -> int:
    return int(tables["art_demand_scenarios"]["scenario"].nunique())


def trend_f_per_year(tables: Tables) -> float | None:
    """The warming trend the run moved its weather years along, or None when it replayed them as recorded."""
    scenarios = tables["art_demand_scenarios"]
    # Runs made before the trend existed lack the column, or hold nulls where the warehouse added it later.
    if "trend_f_per_year" not in scenarios or scenarios["trend_f_per_year"].isna().all():
        return None
    return float(scenarios["trend_f_per_year"].iloc[0])


def is_trended(tables: Tables) -> bool:
    return trend_f_per_year(tables) is not None


def peaking_months(plan: pd.DataFrame) -> list[str]:
    return [month_name(month) for month in plan.loc[plan["peaking_active"].astype(bool), "month"]]


def scenario_totals(tables: Tables) -> pd.Series:
    """Plan-year demand of each weather year, before the efficiency programs."""
    scenarios = tables["art_demand_scenarios"]
    total = scenarios["residential_mmcf"] + scenarios["commercial_mmcf"]
    return total.groupby(scenarios["scenario"]).sum()


def reference_figure(tables: Tables, column: str) -> float:
    """A figure of the optimised plan on the default weather window, which every run is scored on."""
    return float(strategies_by_name(tables).loc[OPTIMISED, f"reference_{column}"])
