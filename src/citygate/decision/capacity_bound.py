"""The most demand the filed contracts could ever serve, in each weather year and storm-surge state.

A shortfall at this ceiling is a capacity limit: no way of committing in advance avoids it. A shortfall
below it is the price of a planning choice.

The ceiling is the supply plan's own program (optimisation.py) with the surge certain and every price and
fee at zero, so serving gas is the only aim. Reusing it keeps the physics identical to the plan's: overhauls,
flooded capacity and storage limits included. It may also choose the commitments knowing the year and the
surge, which no real plan can, so the ceiling is never too low.
"""

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from citygate.decision.optimisation import (
    Outcome,
    SupplyAssumptions,
    SurgeSupply,
    outcomes_year_by_year,
    solve_supply_plan,
)

# Any figure far above the overhaul tie-break does: it only has to make serving gas the sole aim.
_UNSERVED_PENALTY = 1000.0  # $/Mcf

# A resource is at its limit when this small addition to it serves more gas.
_EXTRA_MMCF_PER_MONTH = 1.0
_EXTRA_WITHDRAWAL_SHARE = 0.01
_SERVES_MORE_MMCF = 1e-3

# Served fractions this close differ only by solver noise.
AT_BOUND_TOLERANCE = 1e-5


@dataclass(frozen=True)
class CapacityBound:
    served_fraction: float
    unserved_mmcf: float
    limits: tuple[str, ...]  # the resources of which more would serve more; empty when all demand is served


def capacity_bound(demand: np.ndarray, supply: SurgeSupply, assumptions: SupplyAssumptions) -> CapacityBound:
    """The ceiling on service for one year's demand under one surge state, and what holds it there."""
    best = _most_servable(demand, supply, assumptions)
    limits = ()
    if best.unserved_mmcf > _SERVES_MORE_MMCF:
        limits = tuple(
            resource
            for resource, enlarged in _with_more_of_each_resource(supply, assumptions).items()
            if _most_servable(demand, *enlarged).unserved_mmcf < best.unserved_mmcf - _SERVES_MORE_MMCF
        )
    return CapacityBound(best.served_fraction, best.unserved_mmcf, limits)


def lowest_ceiling_served_fraction(demand_scenarios: np.ndarray, assumptions: SupplyAssumptions) -> float:
    """The lowest ceiling of any weather year and surge state: no plan's single worst case can be above it."""
    no_prices = np.zeros(np.shape(demand_scenarios)[-1])
    return min(
        outcome.served_fraction
        for supply in assumptions.states()
        for outcome in outcomes_year_by_year(demand_scenarios, no_prices, _only_service_counts(supply, assumptions))
    )


def _most_servable(demand: np.ndarray, supply: SurgeSupply, assumptions: SupplyAssumptions) -> Outcome:
    only_service = _only_service_counts(supply, assumptions)
    return solve_supply_plan(demand, np.zeros(len(demand)), only_service).outcomes[0]


def _only_service_counts(supply: SurgeSupply, assumptions: SupplyAssumptions) -> SupplyAssumptions:
    """The assumptions of the ceiling: this surge for certain, and no price or fee to weigh against serving gas."""
    return replace(
        assumptions,
        surge_states=(replace(supply, probability=1.0),),
        unserved_penalty=_UNSERVED_PENALTY,
        storage_injection_fee=0.0,
        storage_withdrawal_fee=0.0,
        peaking_standby_fee_musd=0.0,
    )


def _with_more_of_each_resource(
    supply: SurgeSupply, assumptions: SupplyAssumptions
) -> dict[str, tuple[SurgeSupply, SupplyAssumptions]]:
    extra = _EXTRA_MMCF_PER_MONTH
    more_pipeline = (
        replace(supply, pipeline_capacity=supply.pipeline_capacity + extra),
        replace(assumptions, pipeline_capacity=assumptions.pipeline_capacity + extra),
    )
    faster_withdrawal = replace(
        assumptions,
        storage_withdrawal_limit_fraction=assumptions.storage_withdrawal_limit_fraction + _EXTRA_WITHDRAWAL_SHARE,
    )
    return {
        "pipeline": more_pipeline,
        "storage withdrawal": (supply, faster_withdrawal),
        "peaking": (replace(supply, peaking_capacity=supply.peaking_capacity + extra), assumptions),
    }


@dataclass(frozen=True)
class BoundSummary:
    """What a run's stored ceilings say about reaching a service target."""

    lowest_served_fraction: float  # the lowest ceiling of any case: no plan's worst case can be above it
    shortfall_mmcf: float  # the most gas any case still lacks for the target at its ceiling
    limits: str  # the resources at their limit in that case

    def is_reached_by(self, lowest_served: float) -> bool:
        """Whether a plan whose worst case is `lowest_served` is as good as any plan could be there."""
        return lowest_served >= self.lowest_served_fraction - AT_BOUND_TOLERANCE


def shortfall_to_target_sql(target: float) -> str:
    """The same figure as `_shortfall_mmcf`, over one stored row; a case served in full lacks nothing."""
    return (
        "coalesce(capacity_bound_unserved_mmcf "
        f"* (1 - {1 - target!r} / nullif(1 - capacity_bound_served_fraction, 0)), 0)"
    )


def _shortfall_mmcf(cases: pd.DataFrame, target: float) -> pd.Series:
    """Unserved gas at the ceiling beyond what the target allows. Demand is unserved / (1 - served)."""
    short_share = 1 - cases["capacity_bound_served_fraction"]
    demand = cases["capacity_bound_unserved_mmcf"] / short_share.where(short_share > 0)
    return (cases["capacity_bound_unserved_mmcf"] - (1 - target) * demand).fillna(0.0)


def summarise_capacity_bound(surge_outcomes: pd.DataFrame, target: float) -> BoundSummary | None:
    """None for a run written before the ceilings were stored."""
    if "capacity_bound_served_fraction" not in surge_outcomes:
        return None
    cases = surge_outcomes.dropna(subset=["capacity_bound_served_fraction"])
    if cases.empty:
        return None
    shortfall = _shortfall_mmcf(cases, target)
    return BoundSummary(
        lowest_served_fraction=float(cases["capacity_bound_served_fraction"].min()),
        shortfall_mmcf=float(shortfall.max()),
        limits=str(cases.loc[shortfall.idxmax(), "capacity_bound_limits"]),
    )
