"""The supply plan stores its break-even moves when, and only when, it misses the service target."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.core.contracts import (
    Capacity,
    DemandAdjustment,
    ScenarioSet,
    SupplyPlan,
    SupplyTerms,
    plan_months,
)
from citygate.decision import planning
from citygate.decision.planning import plan_supply

MONTHS = plan_months(date(2026, 9, 1))
JANUARY = 4


def _plan(january_demand: float, *, search_break_even: bool = True) -> SupplyPlan:
    """One weather year, a 1,000 MMcf pipeline and 150 MMcf of peaking, with a January that may not fit."""
    demand = np.full((1, 12), 500.0)
    demand[0, JANUARY] = january_demand
    scenarios = ScenarioSet(
        months=MONTHS, weather_years=(2015,), residential_mmcf=demand * 0.6, commercial_mmcf=demand * 0.4
    )
    adjustment = DemandAdjustment(
        months=MONTHS,
        residential_reduction_mmcf=np.zeros(12),
        detail=pd.DataFrame(columns=list(DemandAdjustment.DETAIL_COLUMNS)),
    )
    terms = SupplyTerms(
        values={
            "pipeline_capacity_mmcf": 1000.0, "storage_capacity_mmcf": 0.0, "peaking_capacity_mmcf": 150.0,
            "pipeline_min_take_fraction": 0.3, "storage_injection_fee_per_mcf": 0.15,
            "storage_withdrawal_fee_per_mcf": 0.1, "peaking_price_multiple": 2.0,
            "peaking_standby_fee_musd": 0.1, "unserved_penalty_per_mcf": 6.0, "surplus_resale_fraction": 0.5,
        },
        citations={},
    )
    full = {resource: np.ones(12) for resource in ("pipeline", "peaking", "storage")}
    capacity = Capacity(months=MONTHS, detail=pd.DataFrame(columns=list(Capacity.DETAIL_COLUMNS)), **full)
    history = pd.DataFrame({
        "month": pd.date_range("2022-01-01", periods=48, freq="MS"), "citygate_price": 5.0,
    })
    return plan_supply(scenarios, adjustment, terms, capacity, history, search_break_even=search_break_even)


def test_a_plan_that_misses_the_target_stores_the_moves_that_would_meet_it():
    plan = _plan(january_demand=1310.0)

    moves = plan.tables()["art_break_even"].set_index("input")

    assert moves.loc["Pipeline capacity", "plan_move"] == pytest.approx(0.024)
    assert moves.loc["Demand level", "plan_move"] == pytest.approx(0.021)
    pipeline = moves.loc["Pipeline capacity"]
    assert pipeline["added_cost_musd"] == pytest.approx(pipeline["cost_musd"] - plan.expected_cost_musd)


def test_a_plan_that_meets_the_target_stores_no_moves():
    plan = _plan(january_demand=1100.0)

    assert plan.break_even.empty
    assert "art_break_even" not in plan.tables()



def test_a_plan_made_without_the_search_stores_no_moves_even_when_it_misses(monkeypatch):
    monkeypatch.setattr(planning, "break_even_table", lambda *args, **kwargs: pytest.fail("the search ran"))

    plan = _plan(january_demand=1310.0, search_break_even=False)

    assert plan.break_even.empty
