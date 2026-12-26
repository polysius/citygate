"""The ceiling on service that no commitment can exceed."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from citygate.decision.capacity_bound import capacity_bound, summarise_capacity_bound
from citygate.decision.optimisation import SupplyAssumptions, solve_supply_plan

PRICES = np.full(12, 6.0)
ASSUMPTIONS = SupplyAssumptions(pipeline_capacity=1_000.0, storage_capacity=1_000.0, peaking_capacity=200.0)
ONLY_STATE = ASSUMPTIONS.states()[0]


def test_demand_beyond_every_capacity_bounds_service_below_one_and_the_plan_reaches_it():
    demand = np.full(12, 500.0)
    demand[4] = 2_000.0  # 1000 of pipeline, 350 of withdrawal and 200 of peaking leave 450 short

    bound = capacity_bound(demand, ONLY_STATE, ASSUMPTIONS)
    planned = solve_supply_plan(demand, PRICES, ASSUMPTIONS).outcomes[0]

    assert bound.unserved_mmcf == pytest.approx(450.0)
    assert bound.served_fraction == pytest.approx(1 - 450.0 / demand.sum())
    assert planned.served_fraction == pytest.approx(bound.served_fraction)
    assert bound.limits == ("pipeline", "storage withdrawal", "peaking")


def test_demand_within_capacity_has_a_bound_of_one_and_no_limit():
    bound = capacity_bound(np.full(12, 500.0), ONLY_STATE, ASSUMPTIONS)

    assert bound.served_fraction == pytest.approx(1.0)
    assert bound.limits == ()


def test_a_resource_that_stays_idle_is_not_named_as_a_limit():
    empty_storage = replace(ASSUMPTIONS, storage_start_fraction=0.0)
    demand = np.full(12, 2_000.0)  # short every month, so there is never gas to spare for storage

    assert capacity_bound(demand, ONLY_STATE, empty_storage).limits == ("pipeline", "peaking")


def test_the_summary_takes_the_lowest_ceiling_and_the_largest_shortfall():
    cases = pd.DataFrame({
        "capacity_bound_served_fraction": [1.0, 0.99, 0.95],
        "capacity_bound_unserved_mmcf": [0.0, 10.0, 50.0],
        "capacity_bound_limits": ["", "peaking", "pipeline"],
    })

    summary = summarise_capacity_bound(cases, 0.98)

    assert summary.lowest_served_fraction == 0.95
    assert summary.shortfall_mmcf == pytest.approx(30.0)  # 50 unserved of 1000, against the 20 allowed
    assert summary.limits == "pipeline"
    assert summary.is_reached_by(0.95)
    assert not summary.is_reached_by(0.949)


def test_a_run_without_stored_ceilings_has_no_summary():
    assert summarise_capacity_bound(pd.DataFrame({"served_fraction": [0.9]}), 0.98) is None
