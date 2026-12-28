"""How far inputs of small supply plans must move before the service target is in reach."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.core.contracts import Capacity, SupplyTerms, SurgeCapacity, plan_months
from citygate.decision import assumptions, break_even
from citygate.decision.break_even import DIRECTIONS, break_even_table
from citygate.decision.capacity_bound import lowest_ceiling_served_fraction
from citygate.decision.optimisation import ServiceFloorError, SolveStoppedError, solve_supply_plan
from citygate.decision.planning import TARGET_MET, value_service_target
from citygate.decision.sensitivity import INPUTS, PlanInputs

MONTHS = plan_months(date(2026, 9, 1))
JANUARY = 4
PIPELINE = "Pipeline capacity"


def _capacity(share=1.0):
    full = {resource: np.full(12, share) for resource in ("pipeline", "peaking", "storage")}
    return Capacity(months=MONTHS, detail=pd.DataFrame(columns=list(Capacity.DETAIL_COLUMNS)), **full)


def _inputs(january_demand=1310.0, storage=0.0, peaking=150.0, capacity=None):
    """One weather year whose January is above what the pipeline and peaking can deliver.

    With the defaults, January is 160 MMcf short and the target allows 136.2 of the year's 6,810 MMcf to go
    unserved. So the pipeline needs 2.4% more, peaking 15.9% more, or demand 2.1% less, and there is no storage.
    """
    demand = np.full(12, 500.0)
    demand[JANUARY] = january_demand
    return PlanInputs(
        months=MONTHS,
        demand_before_programs=demand[np.newaxis],
        program_reduction=np.zeros(12),
        prices=np.full(12, 5.0),
        terms=SupplyTerms(
            values={
                "pipeline_capacity_mmcf": 1000.0, "storage_capacity_mmcf": storage, "peaking_capacity_mmcf": peaking,
                "pipeline_min_take_fraction": 0.3, "storage_injection_fee_per_mcf": 0.15,
                "storage_withdrawal_fee_per_mcf": 0.1, "peaking_price_multiple": 2.0,
                "peaking_standby_fee_musd": 0.1, "unserved_penalty_per_mcf": 6.0, "surplus_resale_fraction": 0.5,
            },
            citations={},
        ),
        capacity=capacity or _capacity(),
    )


def _only_pipeline(monkeypatch):
    monkeypatch.setattr(break_even, "DIRECTIONS", {PIPELINE: break_even.UP})


def _solver_that_fails_below(monkeypatch, pipeline_mmcf, error):
    """Every search for a plan meeting the target raises ``error`` until the pipeline reaches ``pipeline_mmcf``."""

    def solve(demand, prices, supply, **options):
        if np.max(supply.pipeline_capacity) < pipeline_mmcf - 1e-6:
            raise error
        return solve_supply_plan(demand, prices, supply, **options)

    monkeypatch.setattr(assumptions, "solve_supply_plan", solve)


def test_each_input_breaks_even_where_its_shortfall_is_made_up():
    rows = break_even_table(_inputs()).set_index("input")

    assert rows["ceiling_move"].to_dict() == pytest.approx({
        PIPELINE: 0.024, "Storage capacity": np.nan, "Peaking capacity": 0.159,
        "Storage withdrawal limit": np.nan, "Demand level": 0.021,
    }, nan_ok=True)
    pd.testing.assert_series_equal(rows["plan_move"], rows["ceiling_move"], check_names=False)
    assert rows.loc["Demand level", "direction"] == break_even.DOWN
    assert rows.loc[PIPELINE, "status"] == break_even.FOUND
    assert rows.loc["Storage capacity", "status"] == "beyond 50%"
    assert rows.loc[PIPELINE, "added_cost_musd"] > 0


def test_a_move_past_the_largest_searched_is_not_guessed(monkeypatch):
    _only_pipeline(monkeypatch)

    row = break_even_table(_inputs(january_demand=2000.0)).iloc[0]

    assert row["status"] == break_even.BEYOND_LARGEST
    assert row[["ceiling_move", "plan_move", "cost_musd", "added_cost_musd"]].isna().all()


def test_a_target_already_met_needs_no_move(monkeypatch):
    _only_pipeline(monkeypatch)

    row = break_even_table(_inputs(january_demand=1100.0)).iloc[0]

    assert (row["ceiling_move"], row["plan_move"], row["status"]) == (0.0, 0.0, break_even.FOUND)


def test_a_plan_can_need_a_larger_move_than_the_ceiling(monkeypatch):
    _only_pipeline(monkeypatch)
    _solver_that_fails_below(monkeypatch, 1100.0, ServiceFloorError("proved"))

    row = break_even_table(_inputs()).iloc[0]

    assert row["ceiling_move"] == pytest.approx(0.024)
    assert row["plan_move"] == pytest.approx(0.100)
    assert row["status"] == break_even.FOUND


def test_a_solve_stopped_without_proof_leaves_the_plan_move_as_an_upper_bound(monkeypatch):
    _only_pipeline(monkeypatch)
    _solver_that_fails_below(monkeypatch, 1100.0, SolveStoppedError("time limit"))

    row = break_even_table(_inputs()).iloc[0]

    assert row["plan_move"] == pytest.approx(0.100)
    assert row["status"] == break_even.PLAN_AT_MOST


def test_no_answer_from_the_solver_is_reported_as_unknown(monkeypatch):
    _only_pipeline(monkeypatch)
    _solver_that_fails_below(monkeypatch, np.inf, SolveStoppedError("time limit"))

    row = break_even_table(_inputs()).iloc[0]

    assert row["status"] == break_even.UNKNOWN
    assert row["ceiling_move"] == pytest.approx(0.024)
    assert pd.isna(row["plan_move"])


@pytest.mark.parametrize("served_at_most", [0.98 + 5e-7, 0.98 - 5e-8])
def test_a_target_the_service_target_study_calls_met_needs_no_move(monkeypatch, served_at_most):
    """The best any plan serves is within solver noise of the target, closer than the service floor's margin."""
    _only_pipeline(monkeypatch)
    # January can get 1,150 MMcf, and the other months 5,500 MMcf between them.
    january = (1150.0 + 5500.0 * (1 - served_at_most)) / served_at_most
    inputs = _inputs(january_demand=january)
    study = value_service_target(
        inputs.demand(), MONTHS, inputs.prices, inputs.terms, inputs.capacity, expected_cost_musd=0.0
    )
    met = study.set_index("asset_id").loc["no site", "status"] == TARGET_MET

    row = break_even_table(inputs).iloc[0]

    assert (row["plan_move"] == 0.0) == met
    if met:
        assert (row["ceiling_move"], row["status"]) == (0.0, break_even.FOUND)


def test_the_ceiling_never_falls_as_an_input_moves_toward_the_target():
    """The searches rely on this: with storage, a surge that derates every resource, and take-or-pay."""
    states = (SurgeCapacity(0.0, 0.8, _capacity()), SurgeCapacity(2.0, 0.2, _capacity(0.7)))
    capacity = replace(_capacity(), surge_states=states, without_flood=_capacity(), risk_month=MONTHS[JANUARY])
    inputs = _inputs(january_demand=1800.0, storage=600.0, capacity=capacity)
    movable = {one.name: one for one in INPUTS}

    for name, direction in DIRECTIONS.items():
        sign = 1 if direction == break_even.UP else -1
        moved = [movable[name].scaled(inputs, 1 + sign * move) for move in (0.0, 0.1, 0.2, 0.35, 0.5)]
        ceilings = [lowest_ceiling_served_fraction(one.demand(), one.assumptions()) for one in moved]

        assert np.diff(ceilings).min() >= -1e-9, name
        assert ceilings[-1] > ceilings[0], name

