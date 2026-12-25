"""Losing equipment never lowers the expected cost of the optimised plan.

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


def expected_cost(**available: np.ndarray) -> float:
    full = {resource: np.ones(12) for resource in RESOURCES}
    detail = pd.DataFrame(columns=list(Capacity.DETAIL_COLUMNS))
    capacity = Capacity(months=MONTHS, detail=detail, **{**full, **available})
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
