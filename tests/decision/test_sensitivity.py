"""Stepping each input of a small supply plan down and up."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.core.contracts import Capacity, SupplyTerms, SurgeCapacity, plan_months
from citygate.decision import sensitivity
from citygate.decision.sensitivity import INPUTS, PlanInputs, sensitivity_table

MONTHS = plan_months(date(2026, 9, 1))
JANUARY = 4


def _capacity(surge_states=()):
    full = {resource: np.ones(12) for resource in ("pipeline", "peaking", "storage")}
    detail = pd.DataFrame(columns=list(Capacity.DETAIL_COLUMNS))
    calm = Capacity(months=MONTHS, detail=detail, **full)
    if not surge_states:
        return calm
    return replace(calm, surge_states=surge_states, without_flood=calm, risk_month=MONTHS[JANUARY])


def _inputs(january_demand=1050.0, capacity=None):
    """One winter peak above the pipeline, so that contracting peaking is a real choice. No storage."""
    demand = np.full(12, 500.0)
    demand[JANUARY] = january_demand
    return PlanInputs(
        months=MONTHS,
        demand_before_programs=np.stack([demand, demand]),
        program_reduction=np.zeros(12),
        prices=np.full(12, 5.0),
        terms=SupplyTerms(
            values={
                "pipeline_capacity_mmcf": 1000.0, "storage_capacity_mmcf": 0.0, "peaking_capacity_mmcf": 200.0,
                "pipeline_min_take_fraction": 0.3, "storage_injection_fee_per_mcf": 0.15,
                "storage_withdrawal_fee_per_mcf": 0.1, "peaking_price_multiple": 2.0,
                "peaking_standby_fee_musd": 0.1, "unserved_penalty_per_mcf": 60.0, "surplus_resale_fraction": 0.5,
            },
            citations={},
        ),
        capacity=capacity or _capacity(),
    )


def _input_named(name):
    return next(movable for movable in INPUTS if movable.name == name)


def _rows(inputs, name, step=sensitivity.STEP):
    table = sensitivity_table(inputs, movable=(_input_named(name),), step=step)
    return [table.iloc[index] for index in range(len(table))]


@pytest.mark.parametrize("name", [movable.name for movable in INPUTS])
def test_a_move_of_nothing_reproduces_the_baseline(name):
    baseline, down, up = _rows(_inputs(), name, step=0.0)

    for row in (down, up):
        assert row["expected_cost_musd"] == pytest.approx(baseline["expected_cost_musd"])
        assert row["lowest_served_fraction"] == pytest.approx(baseline["lowest_served_fraction"])
        assert not row["peaking_added"] and not row["peaking_dropped"] and row["nomination_months_moved"] == 0


def test_a_higher_price_level_raises_cost_and_a_lower_one_lowers_it():
    baseline, down, up = _rows(_inputs(), "Citygate price level")

    assert down["expected_cost_musd"] < baseline["expected_cost_musd"] < up["expected_cost_musd"]


def test_a_move_that_changes_the_peaking_months_is_flagged():
    # January is 50 MMcf above the pipeline. Ten per cent less demand fits under it, so peaking is dropped.
    _, down, up = _rows(_inputs(january_demand=1050.0), "Demand level")

    assert down["peaking_dropped"] == (MONTHS[JANUARY],)
    assert not up["peaking_dropped"] and not up["peaking_added"]


def test_surge_chances_scale_and_the_calm_state_takes_the_remainder():
    states = (SurgeCapacity(0.0, 0.8, _capacity()), SurgeCapacity(2.0, 0.2, _capacity()))

    moved = _input_named("Storm surge probabilities").scaled(_inputs(capacity=_capacity(states)), 1.1)

    assert [state.probability for state in moved.capacity.surge_states] == pytest.approx([0.78, 0.22])
