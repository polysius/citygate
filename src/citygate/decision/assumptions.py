"""The service requirement, the optimiser's assumptions as the filed terms and the capacity set them, and the search
for a plan that meets the requirement.

The plan (planning.py), the sensitivity table and the break-even table all start from these.
"""

import numpy as np

from citygate.core.contracts import Capacity, SupplyTerms
from citygate.decision.maintenance import overhaul_jobs
from citygate.decision.optimisation import (
    ServiceFloorError,
    SolvedPlan,
    SolveStoppedError,
    SupplyAssumptions,
    SurgeSupply,
    solve_supply_plan,
)

# R2: the share of demand to serve in every weather year the plan is fitted to, under every storm surge.
SERVICE_TARGET = 0.98

# The filing states fees, the peaking price multiple, the standby fee, the penalty and the resale
# fraction. It does not state these operating limits, so they keep forecast-to-decision's defaults.
_OPERATING_LIMITS = SupplyAssumptions(0.0, 0.0, 0.0)


def assumptions_from_terms(terms: SupplyTerms, capacity: Capacity) -> SupplyAssumptions:
    """The filed contract sizes, the share of them available each month, and the filed prices and fees."""
    surge_states = tuple(
        SurgeSupply(
            state.surge_m,
            state.probability,
            pipeline_capacity=terms["pipeline_capacity_mmcf"] * state.capacity.pipeline,
            storage_capacity=terms["storage_capacity_mmcf"] * state.capacity.storage,
            peaking_capacity=terms["peaking_capacity_mmcf"] * state.capacity.peaking,
        )
        for state in capacity.surge_states
    )
    surge_known_month = capacity.months.index(capacity.risk_month) if capacity.surge_states else None
    return SupplyAssumptions(
        surge_states=surge_states,
        surge_known_month=surge_known_month,
        maintenance=overhaul_jobs(capacity, terms["pipeline_capacity_mmcf"]),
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


def lowest_served_fraction(plan: SolvedPlan) -> float:
    """The single worst case: the lowest served fraction in any weather year under any surge state.

    Only surge states with a chance are solved (SupplyAssumptions.states), so every case here can happen.
    """
    return min(o.served_fraction for _, outcomes in plan.surge_outcomes for o in outcomes)


def find_plan_meeting_target(
    demand: np.ndarray, prices: np.ndarray, assumptions: SupplyAssumptions, time_limit_seconds: float | None
) -> SolvedPlan | None:
    """A plan whose worst case passes the strict verdict, ``served >= SERVICE_TARGET``, or None when none does.

    The service target study and the break-even search both decide with this, so that they agree on the same
    inputs. The floor with its margin comes first. It rejects a case that can reach the target but not the margin
    above it, so two more attempts follow. The plan with no floor is the one the optimised and protected figures
    report, so if it meets the target they agree with it. A floor with no margin finds the plans that must pay to
    reach exactly the target.

    An attempt that runs out of time settles nothing, so the next one is still tried. If the floor with no margin
    then has no solution, that proves no plan meets the target, so the answer is None despite the earlier time-out.
    SolveStoppedError is raised only when no attempt found a passing plan, none proved that no plan exists and at
    least one ran out of time.
    """
    floor_without_margin = {"service_floor": SERVICE_TARGET, "service_floor_margin": 0.0}
    attempts = ({"service_floor": SERVICE_TARGET}, {}, floor_without_margin)
    stopped = None
    for attempt in attempts:
        try:
            plan = solve_supply_plan(
                demand, prices, assumptions, time_limit_seconds=time_limit_seconds, **attempt
            )
        except ServiceFloorError:
            if attempt is floor_without_margin:
                return None
            continue  # the margin can rule out a case that reaches the target itself
        except SolveStoppedError as error:
            stopped = error
            continue
        if lowest_served_fraction(plan) >= SERVICE_TARGET:
            return plan
    if stopped is not None:
        raise stopped
    return None
