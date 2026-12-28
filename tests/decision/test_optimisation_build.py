"""One program reused from weather year to weather year answers as a program built for each year does."""

from dataclasses import astuple

import numpy as np
import pytest

from citygate.decision.capacity_bound import capacity_bound, lowest_ceiling_served_fraction
from citygate.decision.maintenance import Overhaul, OverhaulJob
from citygate.decision.optimisation import (
    SupplyAssumptions,
    SurgeSupply,
    outcomes_year_by_year,
    solve_supply_plan,
)

N_MONTHS = 6
N_YEARS = 8


def random_case(seed: int) -> tuple[np.ndarray, np.ndarray, SupplyAssumptions]:
    """Demand, prices and assumptions, short of capacity in some years; odd seeds have overhauls and flood risk."""
    rng = np.random.default_rng(seed)
    demand = rng.uniform(40, 130, (N_YEARS, N_MONTHS))
    pipeline = rng.uniform(60, 100, N_MONTHS)
    storage, peaking = rng.uniform(60, 130), rng.uniform(5, 15)
    jobs, states = (), ()
    if seed % 2:
        choices = tuple(Overhaul("T1", month, np.eye(N_MONTHS)[month] * 20) for month in (1, 2, 4))
        jobs = (OverhaulJob("T1", usual=choices[-1], choices=choices),)
        states = (
            SurgeSupply(0.0, 0.8, pipeline, storage, peaking),
            SurgeSupply(2.0, 0.2, pipeline * 0.5, storage * 0.7, 0.0),
        )
    assumptions = SupplyAssumptions(
        pipeline,
        storage,
        peaking,
        contracted_pipeline_capacity=90.0,
        contracted_storage_capacity=100.0,
        maintenance=jobs,
        surge_states=states,
        surge_known_month=3 if states else None,
    )
    return demand, rng.uniform(3, 14, N_MONTHS), assumptions


@pytest.mark.parametrize("seed", range(10))
def test_each_year_in_a_reused_program_matches_a_program_of_its_own(seed):
    demand, prices, assumptions = random_case(seed)

    reused = list(outcomes_year_by_year(demand, prices, assumptions))

    fresh = [solve_supply_plan(year, prices, assumptions).outcomes[0] for year in demand]
    assert len(reused) == N_YEARS
    for one, other in zip(reused, fresh, strict=True):
        assert np.hstack(astuple(one)) == pytest.approx(np.hstack(astuple(other)), rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("seed", range(4))
def test_the_lowest_ceiling_is_the_lowest_of_the_ceilings_case_by_case(seed):
    demand, _, assumptions = random_case(seed)

    lowest = lowest_ceiling_served_fraction(demand, assumptions)

    case_by_case = min(
        capacity_bound(year, supply, assumptions).served_fraction
        for supply in assumptions.states()
        for year in demand
    )
    assert lowest == pytest.approx(case_by_case, rel=1e-9)
