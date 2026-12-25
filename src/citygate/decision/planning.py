"""Turn the upstream artifacts into the inputs of the supply optimiser, and its answer into a SupplyPlan.

Everything here is a pure function of artifacts and frames. The node adapter in nodes.py
reads the warehouse and calls these.
"""

from datetime import date

import numpy as np
import pandas as pd

from citygate.core.contracts import MONTHS_PER_PLAN, Capacity, DemandAdjustment, ScenarioSet, SupplyPlan, SupplyTerms
from citygate.decision.optimisation import (
    Commitments,
    SolvedPlan,
    SupplyAssumptions,
    rule_of_thumb_commitments,
    solve_supply_plan,
)

PRICE_YEARS = 3
OPTIMISED = "optimised"
RULE_OF_THUMB = "rule_of_thumb"

# The filing states fees, the peaking price multiple, the standby fee, the penalty and the resale
# fraction. It does not state these operating limits, so they keep forecast-to-decision's defaults.
_OPERATING_LIMITS = SupplyAssumptions(0.0, 0.0, 0.0)


def citygate_prices_for_plan(gas_monthly: pd.DataFrame, months: tuple[date, ...]) -> np.ndarray:
    """The citygate price ($/Mcf) for each plan month.

    ASSUMPTION: next year's price for a calendar month is the mean of that calendar month over the
    last three complete calendar years of history. A year is complete when it has a price for all
    twelve months. This is a stand-in for a price forecast, not a forecast: it carries no trend
    and no information about the plan year's own market.
    """
    prices = gas_monthly.dropna(subset=["citygate_price"]).copy()
    prices["month"] = pd.to_datetime(prices["month"])
    prices["year"] = prices["month"].dt.year
    complete_years = prices.groupby("year")["month"].nunique().loc[lambda n: n == MONTHS_PER_PLAN].index
    if len(complete_years) < PRICE_YEARS:
        raise ValueError(f"Need {PRICE_YEARS} complete years of citygate prices, found {len(complete_years)}")
    recent = prices[prices["year"].isin(complete_years[-PRICE_YEARS:])]
    by_calendar_month = recent.groupby(recent["month"].dt.month)["citygate_price"].mean()
    return np.array([by_calendar_month[m.month] for m in months])


def adjusted_demand(scenarios: ScenarioSet, adjustment: DemandAdjustment) -> np.ndarray:
    """Scenario demand (scenarios x 12) less the efficiency programs' residential reduction, never below zero."""
    return np.maximum(scenarios.total_mmcf - adjustment.residential_reduction_mmcf, 0.0)


def assumptions_from_terms(terms: SupplyTerms, capacity: Capacity) -> SupplyAssumptions:
    """The filed contract sizes, the share of them available each month, and the filed prices and fees."""
    return SupplyAssumptions(
        pipeline_capacity=terms["pipeline_capacity_mmcf"] * capacity.pipeline,
        storage_capacity=terms["storage_capacity_mmcf"] * capacity.storage,
        peaking_capacity=terms["peaking_capacity_mmcf"] * capacity.peaking,
        contracted_pipeline_capacity=terms["pipeline_capacity_mmcf"],
        contracted_storage_capacity=terms["storage_capacity_mmcf"],
        pipeline_min_take_fraction=terms["pipeline_min_take_fraction"],
        storage_start_fraction=_OPERATING_LIMITS.storage_start_fraction,
        storage_injection_limit_fraction=_OPERATING_LIMITS.storage_injection_limit_fraction,
        storage_withdrawal_limit_fraction=_OPERATING_LIMITS.storage_withdrawal_limit_fraction,
        storage_injection_fee=terms["storage_injection_fee_per_mcf"],
        storage_withdrawal_fee=terms["storage_withdrawal_fee_per_mcf"],
        peaking_price_multiple=terms["peaking_price_multiple"],
        peaking_standby_fee_musd=terms["peaking_standby_fee_musd"],
        unserved_penalty=terms["unserved_penalty_per_mcf"],
        surplus_resale_fraction=terms["surplus_resale_fraction"],
    )


def rule_of_thumb_for(
    demand: np.ndarray, months: tuple[date, ...], assumptions: SupplyAssumptions
) -> Commitments:
    """The planner's usual plan, without paying standby for winter peaking that is unavailable."""
    rule = rule_of_thumb_commitments(
        demand.mean(axis=0), np.array([m.month for m in months]), assumptions
    )
    peaking_available = assumptions.monthly(assumptions.peaking_capacity, len(months)) > 0
    return Commitments(rule.nominations, rule.peaking_active & peaking_available)


def build_supply_plan(
    scenarios: ScenarioSet,
    demand: np.ndarray,
    prices: np.ndarray,
    assumptions: SupplyAssumptions,
    optimised: SolvedPlan,
    rule: SolvedPlan,
) -> SupplyPlan:
    """Fill every SupplyPlan column from the optimised plan and the rule of thumb on the same scenarios."""
    n_months = len(scenarios.months)
    by_month = pd.DataFrame({
        "month": list(scenarios.months),
        "nomination_mmcf": optimised.commitments.nominations,
        "peaking_active": optimised.commitments.peaking_active,
        "mean_demand_mmcf": demand.mean(axis=0),
        "pipeline_cap_mmcf": assumptions.monthly(assumptions.pipeline_capacity, n_months),
        "peaking_cap_mmcf": assumptions.monthly(assumptions.peaking_capacity, n_months),
        "storage_cap_mmcf": assumptions.monthly(assumptions.storage_capacity, n_months),
        "citygate_price": prices,
    })
    outcomes = pd.DataFrame([
        {
            "scenario": s,
            "weather_year": year,
            "total_cost_musd": o.total_cost_musd,
            "unserved_mmcf": o.unserved_mmcf,
            "served_fraction": o.served_fraction,
            "peaking_mmcf": o.peaking_mmcf,
            "storage_withdrawn_mmcf": o.storage_withdrawn_mmcf,
            "surplus_resold_mmcf": o.surplus_resold_mmcf,
        }
        for s, (year, o) in enumerate(zip(scenarios.weather_years, optimised.outcomes, strict=True))
    ])
    strategies = pd.DataFrame([
        {
            "strategy": name,
            "expected_cost_musd": solved.expected_cost_musd,
            "served_fraction": float(np.mean([o.served_fraction for o in solved.outcomes])),
        }
        for name, solved in ((OPTIMISED, optimised), (RULE_OF_THUMB, rule))
    ])
    return SupplyPlan(
        months=scenarios.months,
        by_month=by_month,
        outcomes=outcomes,
        strategies=strategies,
        expected_cost_musd=optimised.expected_cost_musd,
        served_fraction=float(outcomes["served_fraction"].mean()),
    )


def plan_supply(
    scenarios: ScenarioSet,
    adjustment: DemandAdjustment,
    terms: SupplyTerms,
    capacity: Capacity,
    gas_monthly: pd.DataFrame,
    time_limit_seconds: float | None = None,
) -> SupplyPlan:
    """The expected-cost supply plan, and the rule of thumb scored on the same scenarios."""
    demand = adjusted_demand(scenarios, adjustment)
    prices = citygate_prices_for_plan(gas_monthly, scenarios.months)
    assumptions = assumptions_from_terms(terms, capacity)

    optimised = solve_supply_plan(demand, prices, assumptions, time_limit_seconds=time_limit_seconds)
    rule_commitments = rule_of_thumb_for(demand, scenarios.months, assumptions)
    rule = solve_supply_plan(demand, prices, assumptions, fixed=rule_commitments)
    return build_supply_plan(scenarios, demand, prices, assumptions, optimised, rule)
