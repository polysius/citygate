"""Losing equipment, or having to maintain it, never lowers the expected cost of the optimised plan.

Capacity reaches the optimiser through `assumptions_from_terms`, the way the plan node sends it.
"""

import itertools
from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.core.contracts import RESOURCES, Capacity, SupplyTerms, plan_months
from citygate.decision.optimisation import solve_supply_plan
from citygate.decision.planning import assumptions_from_terms
from citygate.world.fleet import FILED_SUPPLY_TERMS

MONTHS = plan_months(date(2026, 9, 1))  # September to August
PRICES = np.array([6.0, 6.5, 8.0, 10.0, 12.0, 11.0, 8.0, 6.0, 5.5, 5.5, 5.5, 6.0])
NORMAL_DEMAND_MMCF = np.array(
    [6_000, 10_000, 22_000, 33_000, 40_000, 34_000, 25_000, 15_000, 9_000, 6_000, 5_000, 5_500.0]
)
# A mild, a normal and a cold winter.
DEMAND_SCENARIOS = np.outer([0.85, 1.0, 1.15], NORMAL_DEMAND_MMCF)

# September, November, January, February, May, July and August: shoulder, peak and off-season months.
DERATED_MONTHS = (0, 2, 4, 5, 8, 10, 11)
# Share of the resource still available in the derated month.
REMAINING_SHARES = (0.0, 0.5, 0.9)
# Solver tolerance, in millions of dollars.
TOLERANCE_MUSD = 1e-2


def overhaul(asset_id: str, earliest_month: int, latest_month: int) -> dict:
    """An overhaul of one of twelve equal turbines, usually started 3 days into the window's last month."""
    return {
        "asset_id": asset_id,
        "resource": "pipeline",
        "share": 1 / 12,
        "duration_days": 21,
        "earliest_month": earliest_month,
        "latest_month": latest_month,
        "rule_start_day": (MONTHS[latest_month] - MONTHS[0]).days + 3,
    }


# Due in November, in January and in May.
THREE_JOBS = (overhaul("CS-N-1", 0, 2), overhaul("CS-N-2", 0, 4), overhaul("CS-N-3", 0, 8))


def expected_cost(*jobs: dict, **available: np.ndarray) -> float:
    full = {resource: np.ones(12) for resource in RESOURCES}
    detail = pd.DataFrame(columns=list(Capacity.DETAIL_COLUMNS))
    maintenance = pd.DataFrame(list(jobs), columns=list(Capacity.MAINTENANCE_COLUMNS))
    capacity = Capacity(months=MONTHS, detail=detail, maintenance=maintenance, **{**full, **available})
    terms = SupplyTerms(values=dict(FILED_SUPPLY_TERMS), citations={})
    assumptions = assumptions_from_terms(terms, capacity)
    return solve_supply_plan(DEMAND_SCENARIOS, PRICES, assumptions).expected_cost_musd


@pytest.fixture(scope="module")
def undamaged_cost() -> float:
    return expected_cost()


@pytest.mark.parametrize("remaining", REMAINING_SHARES)
@pytest.mark.parametrize("month", DERATED_MONTHS)
@pytest.mark.parametrize("resource", RESOURCES)
def test_derating_one_month_never_lowers_expected_cost(undamaged_cost, resource, month, remaining):
    share = np.ones(12)
    share[month] = remaining

    assert expected_cost(**{resource: share}) >= undamaged_cost - TOLERANCE_MUSD


@pytest.mark.parametrize("resource", RESOURCES)
def test_a_deeper_derate_is_never_cheaper_than_a_shallower_one(resource):
    costs = [expected_cost(**{resource: np.full(12, share)}) for share in (1.0, 0.8, 0.5, 0.2, 0.0)]

    assert all(later >= earlier - TOLERANCE_MUSD for earlier, later in itertools.pairwise(costs))


@pytest.mark.parametrize("latest_month", DERATED_MONTHS)
def test_adding_a_maintenance_job_never_lowers_expected_cost(undamaged_cost, latest_month):
    assert expected_cost(overhaul("CS-N-1", 0, latest_month)) >= undamaged_cost - TOLERANCE_MUSD


def test_each_further_maintenance_job_never_lowers_expected_cost():
    costs = [expected_cost(*THREE_JOBS[:n]) for n in range(len(THREE_JOBS) + 1)]

    assert all(later >= earlier - TOLERANCE_MUSD for earlier, later in itertools.pairwise(costs))


def test_narrowing_a_maintenance_window_never_lowers_expected_cost():
    # Each window lies inside the one before it: from September to January down to January alone.
    costs = [expected_cost(overhaul("CS-N-1", earliest, 4)) for earliest in range(5)]

    assert all(later >= earlier - TOLERANCE_MUSD for earlier, later in itertools.pairwise(costs))


@pytest.mark.parametrize("month", DERATED_MONTHS)
def test_derating_the_pipeline_beside_maintenance_never_lowers_expected_cost(month):
    share = np.ones(12)
    share[month] = 0.5  # well above what the three overhauls can take

    assert expected_cost(*THREE_JOBS, pipeline=share) >= expected_cost(*THREE_JOBS) - TOLERANCE_MUSD
