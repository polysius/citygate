"""Flood risk in the optimiser: capacity that depends on a surge state no one knows when committing."""

from dataclasses import replace

import numpy as np
import pytest

from citygate.decision.optimisation import SupplyAssumptions, SurgeSupply, solve_supply_plan
from citygate.decision.planning import flood_free_commitments, lowest_served_fraction

PRICES = np.array([6.0, 6.5, 8.0, 10.0, 12.0, 11.0, 8.0, 6.0, 5.5, 5.5, 5.5, 6.0])
NORMAL_DEMAND = np.array(
    [6_000, 10_000, 22_000, 33_000, 40_000, 34_000, 25_000, 15_000, 9_000, 6_000, 5_000, 5_500.0]
)
DEMAND = np.outer([0.85, 1.0, 1.15], NORMAL_DEMAND)
JANUARY = 4
TOLERANCE_MUSD = 1e-2

DRY = SupplyAssumptions(
    pipeline_capacity=np.full(12, 32_500.0), storage_capacity=np.full(12, 10_000.0),
    peaking_capacity=np.full(12, 3_250.0),
    contracted_pipeline_capacity=32_500.0, contracted_storage_capacity=10_000.0,
)


def surge(probability: float, **share_left: float) -> SupplyAssumptions:
    """DRY with a January surge of this probability that leaves only the given share of some resources."""
    dry = {r: getattr(DRY, f"{r}_capacity") for r in ("pipeline", "storage", "peaking")}
    flooded = {r: capacity.copy() for r, capacity in dry.items()}
    for resource, share in share_left.items():
        flooded[resource][JANUARY] *= share
    states = (
        SurgeSupply(0.0, 1 - probability, **{f"{r}_capacity": c for r, c in dry.items()}),
        SurgeSupply(3.0, probability, **{f"{r}_capacity": c for r, c in flooded.items()}),
    )
    return replace(DRY, surge_states=states)


def test_states_that_lose_nothing_give_the_dry_plan():
    dry = solve_supply_plan(DEMAND, PRICES, DRY)
    harmless = solve_supply_plan(DEMAND, PRICES, surge(0.5))

    assert harmless.expected_cost_musd == pytest.approx(dry.expected_cost_musd, abs=TOLERANCE_MUSD)
    assert np.array_equal(harmless.commitments.peaking_active, dry.commitments.peaking_active)
    assert harmless.commitments.nominations == pytest.approx(dry.commitments.nominations, abs=1.0)


@pytest.mark.parametrize("share_left", [{"peaking": 0.4}, {"storage": 0.5}, {"pipeline": 0.5}, {"pipeline": 0.0}])
def test_adding_flood_risk_never_lowers_the_expected_cost(share_left):
    dry = solve_supply_plan(DEMAND, PRICES, DRY).expected_cost_musd
    costs = [solve_supply_plan(DEMAND, PRICES, surge(p, **share_left)).expected_cost_musd for p in (0.05, 0.5)]

    assert costs[0] >= dry - TOLERANCE_MUSD
    assert costs[1] >= costs[0] - TOLERANCE_MUSD


def test_the_expected_cost_is_the_probability_weighted_cost_of_each_state():
    assumptions = surge(0.2, peaking=0.4)
    plan = solve_supply_plan(DEMAND, PRICES, assumptions)

    weighted = sum(
        state.probability * np.mean([o.total_cost_musd for o in outcomes])
        for state, outcomes in plan.surge_outcomes
    )
    assert plan.expected_cost_musd == pytest.approx(weighted, abs=TOLERANCE_MUSD)
    assert [state.probability for state, _ in plan.surge_outcomes] == [0.8, 0.2]


def test_a_flooded_pipeline_is_still_paid_for_and_delivers_less():
    assumptions = surge(1.0, pipeline=0.5)
    nominations = np.full(12, 20_000.0)
    fixed = solve_supply_plan(DEMAND, PRICES, DRY).commitments
    fixed = replace(fixed, nominations=nominations)

    dry = solve_supply_plan(DEMAND[1], PRICES, DRY, fixed=fixed).outcomes[0]
    flooded = solve_supply_plan(DEMAND[1], PRICES, assumptions, fixed=fixed).outcomes[0]

    assert flooded.total_cost_musd > dry.total_cost_musd
    assert flooded.unserved_mmcf > dry.unserved_mmcf


def test_likely_enough_flood_risk_changes_what_is_contracted():
    dry = solve_supply_plan(DEMAND, PRICES, DRY).commitments
    risky = solve_supply_plan(DEMAND, PRICES, surge(0.99, peaking=0.0)).commitments

    # Standby is no longer worth paying for a plant that will almost surely be under water.
    assert dry.peaking_active[JANUARY]
    assert not risky.peaking_active[JANUARY]


def test_the_plan_stores_what_it_would_have_committed_to_without_flood_risk():
    dry = solve_supply_plan(DEMAND, PRICES, DRY)

    by_month = flood_free_commitments(12, dry.commitments)

    assert list(by_month["nomination_without_flood_mmcf"]) == pytest.approx(list(dry.commitments.nominations))
    assert bool(by_month["peaking_active_without_flood"][JANUARY])


def test_the_worst_single_case_is_the_lowest_service_under_any_surge_that_can_happen():
    flooded = solve_supply_plan(DEMAND, PRICES, surge(0.2, pipeline=0.0))
    every_case = [o.served_fraction for _, outcomes in flooded.surge_outcomes for o in outcomes]

    assert lowest_served_fraction(flooded) == min(every_case)
    assert lowest_served_fraction(flooded) < min(o.served_fraction for o in flooded.outcomes)


def test_a_surge_with_no_chance_is_not_a_case():
    impossible = solve_supply_plan(DEMAND, PRICES, surge(0.0, pipeline=0.0))
    dry = solve_supply_plan(DEMAND, PRICES, DRY)

    assert lowest_served_fraction(impossible) == pytest.approx(min(o.served_fraction for o in dry.outcomes))
