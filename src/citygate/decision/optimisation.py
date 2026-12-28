"""A gas utility's monthly supply plan as a two-stage mixed integer program.

Ported from forecast-to-decision. Before the plan year starts the utility commits to
two things for every month, and one for every turbine overhaul:

* a pipeline nomination, the volume it buys at that month's citygate price,
* whether to contract peaking supply (LNG or propane) for that month, which
  costs a standby fee,
* the month each overhaul is done in, out of the window the turbine's health
  allows (see maintenance.py). It takes pipeline capacity away in that month.

The last two are the integer decisions.

Once the weather and so the demand are known, it adjusts the rest at the
lowest cost: how much to withdraw from or inject into storage, how much
peaking gas to call, how much surplus gas to resell, and how much demand goes
unserved. With flood risk a storm may also take capacity away from one month on,
and until that month the adjustments are the same whether or not it comes.
The weather is different: the adjustments of every month see the whole weather
year, the usual simplification of a two-stage program, which makes every plan
look cheaper than it could be run. `solve_supply_plan` handles both cases:

* many demand scenarios and free commitments: the plan that minimises
  expected cost,
* one demand path and fixed commitments: what a given plan costs when that
  demand happens.

Volumes are in MMcf per month, prices in dollars per Mcf, costs in millions of
dollars. Every assumption lives in `SupplyAssumptions`.

Changes from the source: the three capacities may be a single number or one number
per month, so equipment outages and derates can differ by month. Losing capacity
never lowers the cost of the best plan:

* Take-or-pay is owed on the contracted pipeline capacity. In a month when an
  outage or an overhaul leaves less than the minimum take available, the utility
  receives what it can and still pays for the minimum.
* Storage gas that no longer fits in a derated month, and cannot be withdrawn
  within that month's rate limit, is written off at no value.
"""

from dataclasses import dataclass, fields, replace

import numpy as np
from ortools.linear_solver import pywraplp

from citygate.decision.maintenance import Overhaul, OverhaulJob

# MMcf x $/Mcf is thousands of dollars, so divide by 1000 for millions.
MMCF_PRICE_TO_MUSD = 1 / 1000
SHORTFALL_TOLERANCE_MMCF = 1e-4

# The rule of thumb buys the forecast plus this share as a reserve.
RULE_RESERVE_FRACTION = 0.05

# How `assumptions_from_scenarios` sizes the infrastructure.
PIPELINE_SHARE_OF_PEAK = 0.8
STORAGE_SHARE_OF_ANNUAL_DEMAND = 0.12
PEAKING_SHARE_OF_PEAK = 0.08

# Stop branching when the best plan is provably within this share of the optimum.
DEFAULT_RELATIVE_GAP = 1e-6

# Moving an overhaul off its usual date, and bringing it forward, costs crews' plans and turbine life
# that nothing here prices. This tiny charge only settles ties: among equally cheap schedules a job stays
# on its usual date, or else waits for the latest month. It is left out of every reported cost.
OVERHAUL_TIE_BREAK_MUSD = 1e-4

# By default a service floor is held this much higher, so the solver's tolerance never leaves a case just short
# of it. A case that can only just reach the floor needs a margin of zero, and its result checked.
SERVICE_FLOOR_MARGIN = 1e-6


class ServiceFloorError(RuntimeError):
    """No plan serves the asked share of demand in every weather year and surge state."""


class SolveStoppedError(RuntimeError):
    """The solver stopped with neither a plan nor a proof that there is none, as when the time limit runs out."""


@dataclass(frozen=True)
class SurgeSupply:
    """What is available if one storm surge happens, and how likely that is."""

    surge_m: float
    probability: float
    pipeline_capacity: float | np.ndarray  # MMcf per month
    storage_capacity: float | np.ndarray  # MMcf of working gas
    peaking_capacity: float | np.ndarray  # MMcf per month when contracted


@dataclass(frozen=True)
class SupplyAssumptions:
    """Physical limits and prices. None of these come from the data sources.

    The three capacities are what is available: one number for every month or an array with one
    number per month. The contracted sizes are what was signed for, outages or not. They may be
    left out when the capacity is a single number, which is then also the contracted size.
    """

    pipeline_capacity: float | np.ndarray  # MMcf per month
    storage_capacity: float | np.ndarray  # MMcf of working gas
    peaking_capacity: float | np.ndarray  # MMcf per month when contracted
    contracted_pipeline_capacity: float | None = None  # MMcf per month
    contracted_storage_capacity: float | None = None  # MMcf of working gas
    pipeline_min_take_fraction: float = 0.3  # take-or-pay share of the contracted capacity
    storage_start_fraction: float = 0.8  # share of contracted storage full as the plan year starts
    storage_injection_limit_fraction: float = 0.25  # of capacity per month
    storage_withdrawal_limit_fraction: float = 0.35  # of capacity per month
    storage_injection_fee: float = 0.15  # $/Mcf
    storage_withdrawal_fee: float = 0.10  # $/Mcf
    peaking_price_multiple: float = 2.0  # of the citygate price
    peaking_standby_fee_musd: float = 2.0  # per contracted month
    unserved_penalty: float = 60.0  # $/Mcf, the cost of failing to deliver
    surplus_resale_fraction: float = 0.5  # of the citygate price
    # False: leftover storage gas earns the average price, so a plan may end the year
    # emptier than it began. True: storage must end at least as full as it began and
    # leftover gas earns nothing.
    require_cyclic_storage: bool = False
    # Turbine overhauls still to be given a month. pipeline_capacity is what is available without them.
    maintenance: tuple[OverhaulJob, ...] = ()
    # Storms that may or may not happen, known only after the commitments are made. Each replaces the three
    # capacities above in the recourse; their probabilities sum to 1. Empty means no flood risk.
    surge_states: tuple[SurgeSupply, ...] = ()
    # The plan month (0 for the first) from which it is known which surge state happened: the storm month.
    # Needed when more than one state can happen.
    surge_known_month: int | None = None

    def __post_init__(self) -> None:
        # A negative month would quietly drop every constraint that makes the surge states decide alike.
        if self.surge_known_month is not None and self.surge_known_month < 0:
            raise ValueError(f"surge_known_month must be 0 or later, got {self.surge_known_month}")
        for name, available, contracted in (
            ("pipeline", self.pipeline_capacity, self.contracted_pipeline_capacity),
            ("storage", self.storage_capacity, self.contracted_storage_capacity),
        ):
            if contracted is None and np.ndim(available) > 0:
                raise ValueError(f"Monthly {name} capacity needs contracted_{name}_capacity")
        total = sum(state.probability for state in self.surge_states)
        if self.surge_states and abs(total - 1.0) > 1e-9:
            raise ValueError(f"Surge state probabilities must sum to 1, got {total}")
        if len(self.states()) > 1 and self.surge_known_month is None:
            raise ValueError("Several possible surge states need surge_known_month")

    def states(self) -> tuple[SurgeSupply, ...]:
        """The surge states that can happen; without flood risk, the one state these capacities describe."""
        if not self.surge_states:
            no_surge = SurgeSupply(
                0.0, 1.0, self.pipeline_capacity, self.storage_capacity, self.peaking_capacity
            )
            return (no_surge,)
        return tuple(state for state in self.surge_states if state.probability > 0)

    def monthly(self, capacity: float | np.ndarray, n_months: int) -> np.ndarray:
        """One value per month, whether the capacity was given as a number or as an array."""
        return np.broadcast_to(np.asarray(capacity, dtype=float), (n_months,))

    def take_or_pay_mmcf(self) -> float:
        """The pipeline volume paid for every month, whether or not it can be received."""
        contracted = self.contracted_pipeline_capacity
        if contracted is None:
            contracted = self.pipeline_capacity
        return float(contracted) * self.pipeline_min_take_fraction

    def pipeline_available(self, overhauls: tuple[Overhaul, ...], n_months: int) -> np.ndarray:
        """What the pipeline can deliver in each month once these overhauls are done."""
        lost = sum((overhaul.lost_mmcf for overhaul in overhauls), np.zeros(n_months))
        return self.monthly(self.pipeline_capacity, n_months) - lost

    def min_nomination(self, available: np.ndarray) -> np.ndarray:
        """The take-or-pay volume, or all that is available in a month that cannot carry it."""
        return np.minimum(available, self.take_or_pay_mmcf())

    def start_inventory_mmcf(self) -> float:
        contracted = self.contracted_storage_capacity
        if contracted is None:
            contracted = self.storage_capacity
        return float(contracted) * self.storage_start_fraction


def assumptions_from_scenarios(demand_scenarios: np.ndarray) -> SupplyAssumptions:
    """Size the infrastructure relative to what the planner expects to deliver.

    The pipeline covers part of the expected peak month and the gap is what
    storage and peaking fill. See the three share constants above.
    """
    expected_demand = np.atleast_2d(demand_scenarios).mean(axis=0)
    peak = expected_demand.max()
    return SupplyAssumptions(
        pipeline_capacity=PIPELINE_SHARE_OF_PEAK * peak,
        storage_capacity=STORAGE_SHARE_OF_ANNUAL_DEMAND * expected_demand.sum(),
        peaking_capacity=PEAKING_SHARE_OF_PEAK * peak,
    )


@dataclass(frozen=True)
class Commitments:
    """The decisions made before the weather is known."""

    nominations: np.ndarray  # MMcf per month to be received; take-or-pay may bill more
    peaking_active: np.ndarray  # True for each contracted month
    overhauls: tuple[Overhaul, ...] = ()  # one per maintenance job, in the order of the jobs


@dataclass(frozen=True)
class Outcome:
    """What one demand path cost and delivered under a set of commitments."""

    total_cost_musd: float
    unserved_mmcf: float
    served_fraction: float
    shortfall_months: float  # a whole number for one surge state, an expectation over several
    peaking_mmcf: float
    storage_withdrawn_mmcf: float
    surplus_resold_mmcf: float
    peaking_by_month_mmcf: tuple[float, ...] = ()


@dataclass(frozen=True)
class SolvedPlan:
    commitments: Commitments
    expected_cost_musd: float
    outcomes: list[Outcome]
    # How far the expected cost may sit above the true optimum, as a share of it.
    # Zero when the solver proved optimality; positive when the time limit stopped it early.
    relative_gap: float = 0.0
    # What each surge state does to each demand path; `outcomes` is their probability-weighted mean.
    surge_outcomes: tuple[tuple[SurgeSupply, list[Outcome]], ...] = ()


@dataclass
class _RecourseVariables:
    """The after-the-weather decisions for one scenario."""

    withdraw: list
    inject: list
    inventory: list
    peaking: list
    unserved: list
    surplus: list


def _add_recourse(
    solver: pywraplp.Solver,
    demand: np.ndarray,
    prices: np.ndarray,
    assumptions: SupplyAssumptions,
    nominations: list,
    peaking_active: list,
    pipeline_limit: list | None,
) -> tuple[_RecourseVariables, pywraplp.LinearExpr]:
    """Add one scenario's variables and constraints; return them with its cost.

    `pipeline_limit` caps what arrives of each month's nomination when a storm has cut the pipeline
    after the nomination was made. The nomination is still paid for. None means all of it arrives.
    """
    a = assumptions
    n_months = len(demand)
    months = range(n_months)
    storage = a.monthly(a.storage_capacity, n_months)
    peaking_capacity = a.monthly(a.peaking_capacity, n_months)
    start_inventory = a.start_inventory_mmcf()
    terminal_value = prices.mean()  # leftover gas is worth the average price

    v = _RecourseVariables(
        withdraw=[
            solver.NumVar(0, a.storage_withdrawal_limit_fraction * storage[t], "") for t in months
        ],
        inject=[
            solver.NumVar(0, a.storage_injection_limit_fraction * storage[t], "") for t in months
        ],
        inventory=[solver.NumVar(0, storage[t], "") for t in months],
        peaking=[solver.NumVar(0, solver.infinity(), "") for _ in months],
        unserved=[solver.NumVar(0, float(demand[t]), "") for t in months],
        surplus=[solver.NumVar(0, solver.infinity(), "") for _ in months],
    )
    # Gas lost because it no longer fits. Allowing it in every month, derated or not, is what
    # makes every plan that works with less storage also work with more.
    written_off = [solver.NumVar(0, solver.infinity(), "") for _ in months]

    received = nominations
    if pipeline_limit is not None:
        received = [solver.NumVar(0, solver.infinity(), "") for _ in months]
        for t in months:
            solver.Add(received[t] <= nominations[t])
            solver.Add(received[t] <= pipeline_limit[t])

    for t in months:
        # Gas delivered to customers: what is bought and withdrawn, less what
        # is injected or resold, plus peaking gas. Demand not met is unserved.
        solver.Add(
            received[t] + v.withdraw[t] - v.inject[t] + v.peaking[t] - v.surplus[t]
            + v.unserved[t]
            == float(demand[t])
        )
        previous = start_inventory if t == 0 else v.inventory[t - 1]
        solver.Add(v.inventory[t] == previous + v.inject[t] - v.withdraw[t] - written_off[t])
        solver.Add(v.peaking[t] <= peaking_capacity[t] * peaking_active[t])

    final_inventory = v.inventory[n_months - 1]
    if a.require_cyclic_storage:
        solver.Add(final_inventory >= start_inventory)
        terminal_credit = 0 * final_inventory
    else:
        terminal_credit = terminal_value * final_inventory

    cost = sum(
        a.storage_injection_fee * v.inject[t]
        + a.storage_withdrawal_fee * v.withdraw[t]
        + a.peaking_price_multiple * prices[t] * v.peaking[t]
        + a.unserved_penalty * v.unserved[t]
        - a.surplus_resale_fraction * prices[t] * v.surplus[t]
        for t in months
    ) - terminal_credit
    return v, cost * MMCF_PRICE_TO_MUSD


def _add_overhaul_choice(solver: pywraplp.Solver, jobs: tuple[OverhaulJob, ...]) -> list[list]:
    """One yes/no variable for every way of doing every job, exactly one of them yes per job."""
    picks = [[solver.BoolVar("") for _ in job.choices] for job in jobs]
    for job_picks in picks:
        solver.Add(sum(job_picks) == 1)
    return picks


def _lost_to_overhauls(jobs: tuple[OverhaulJob, ...], picks: list[list], month: int):
    return sum(
        choice.lost_mmcf[month] * pick
        for job, job_picks in zip(jobs, picks, strict=True)
        for choice, pick in zip(job.choices, job_picks, strict=True)
    )


def _overhaul_tie_break(jobs: tuple[OverhaulJob, ...], picks: list[list]):
    return OVERHAUL_TIE_BREAK_MUSD * sum(
        _steps_from_usual(job, choice) * pick
        for job, job_picks in zip(jobs, picks, strict=True)
        for choice, pick in zip(job.choices, job_picks, strict=True)
    )


def _steps_from_usual(job: OverhaulJob, choice: Overhaul) -> int:
    """One step for leaving the usual date, and one for every month the choice is ahead of the latest."""
    latest_month = max(other.start_month for other in job.choices)
    return (choice is not job.usual) + latest_month - choice.start_month


def _least_available(assumptions: SupplyAssumptions, n_months: int) -> np.ndarray:
    """What the pipeline delivers in each month if every job takes the most it could there."""
    most_lost = [np.max([choice.lost_mmcf for choice in job.choices], axis=0) for job in assumptions.maintenance]
    available = assumptions.monthly(assumptions.pipeline_capacity, n_months) - sum(most_lost, np.zeros(n_months))
    return np.maximum(available, 0.0)


def _surge_pipeline_limit(
    supply: SurgeSupply, assumptions: SupplyAssumptions, available: list, n_months: int
) -> list | None:
    """What the pipeline can deliver in each month of a surge state, given what is `available` without it.

    None when the surge does not reach the pipeline.
    ASSUMPTION: a flood takes the same share of what the overhauls leave as of the whole capacity.
    """
    dry = assumptions.monthly(assumptions.pipeline_capacity, n_months)
    flooded = assumptions.monthly(supply.pipeline_capacity, n_months)
    if np.array_equal(dry, flooded):
        return None
    share_left = np.divide(flooded, dry, out=np.zeros(n_months), where=dry > 0)
    return [float(share_left[t]) * available[t] for t in range(n_months)]


def _capacity_key(supply: SurgeSupply, n_months: int) -> bytes:
    return b"".join(
        np.broadcast_to(np.asarray(capacity, dtype=float), (n_months,)).tobytes()
        for capacity in (supply.pipeline_capacity, supply.storage_capacity, supply.peaking_capacity)
    )


def _group_by_capacity(states: tuple[SurgeSupply, ...], n_months: int) -> list[list[SurgeSupply]]:
    """States that leave the same capacity share one set of recourse variables, which keeps the program small."""
    groups: dict[bytes, list[SurgeSupply]] = {}
    for state in states:
        groups.setdefault(_capacity_key(state, n_months), []).append(state)
    return list(groups.values())


def _decide_alike_until_surge_is_known(
    solver: pywraplp.Solver, blocks: list[list], known_month: int | None
) -> None:
    """Make each weather year's adjustments before `known_month` the same in every surge state.

    Nothing tells the states apart until then, so a plan cannot act on which one is coming.
    `blocks` holds, for each group of surge states, one (variables, cost) pair per weather year.
    """
    reference_block, *other_blocks = blocks
    for block in other_blocks:
        for (reference, _), (variables, _) in zip(reference_block, block, strict=True):
            for decision in fields(_RecourseVariables):
                for month in range(known_month):
                    solver.Add(getattr(variables, decision.name)[month] == getattr(reference, decision.name)[month])


def _require_service(
    solver: pywraplp.Solver, variables: _RecourseVariables, demand: np.ndarray, floor: float, margin: float
) -> None:
    """Serve at least ``floor`` of one case's demand over the year, the way ``Outcome.served_fraction`` counts it."""
    allowed_share = max(1.0 - floor - margin, 0.0)
    solver.Add(sum(variables.unserved) <= allowed_share * float(demand.sum()))


def _weighted_mean(weighted: list[tuple[float, Outcome]]) -> Outcome:
    """The expected outcome of one demand path over the surge states, as (probability, outcome) pairs."""
    if len(weighted) == 1:
        return weighted[0][1]

    def mean(name: str):
        return float(sum(probability * getattr(outcome, name) for probability, outcome in weighted))

    peaking_by_month = sum(p * np.array(o.peaking_by_month_mmcf) for p, o in weighted)
    scalars = {f.name: mean(f.name) for f in fields(Outcome) if f.name != "peaking_by_month_mmcf"}
    return Outcome(**scalars, peaking_by_month_mmcf=tuple(peaking_by_month.tolist()))


def _chosen_overhauls(jobs: tuple[OverhaulJob, ...], picks: list[list]) -> tuple[Overhaul, ...]:
    return tuple(
        job.choices[int(np.argmax([pick.solution_value() for pick in job_picks]))]
        for job, job_picks in zip(jobs, picks, strict=True)
    )


def solve_supply_plan(
    demand_scenarios: np.ndarray,
    prices: np.ndarray,
    assumptions: SupplyAssumptions,
    fixed: Commitments | None = None,
    time_limit_seconds: float | None = None,
    relative_gap: float = DEFAULT_RELATIVE_GAP,
    service_floor: float | None = None,
    service_floor_margin: float = SERVICE_FLOOR_MARGIN,
) -> SolvedPlan:
    """Minimise expected cost over the scenarios, optionally with commitments fixed.

    Each demand scenario is crossed with every surge state of the assumptions, weighted by its probability.
    The commitments are shared by all of them. The adjustments made before `surge_known_month` are shared by
    the surge states of the same demand scenario, with fixed commitments too.

    With a time limit the solver returns its best plan when time runs out, and the
    result's `relative_gap` says how far from optimal that plan may be.

    With a `service_floor`, every demand scenario must have at least that share of its year's demand served
    under every surge state. The floor is held `service_floor_margin` higher, and `ServiceFloorError` is raised
    when no plan can do that. Raises `SolveStoppedError` when the time runs out before there is a plan or a proof.
    """
    demand_scenarios = np.atleast_2d(demand_scenarios)
    if not (np.isfinite(demand_scenarios).all() and np.isfinite(prices).all()):
        raise ValueError("Demand and prices must be finite; fill or drop missing months first")
    n_months = demand_scenarios.shape[1]
    known_month = assumptions.surge_known_month
    if known_month is not None and known_month >= n_months:
        raise ValueError(f"surge_known_month is {known_month}, but the plan has only months 0 to {n_months - 1}")
    months = range(n_months)
    take_or_pay = assumptions.take_or_pay_mmcf()
    jobs = assumptions.maintenance

    solver = pywraplp.Solver.CreateSolver("SCIP")
    if time_limit_seconds is not None:
        solver.SetTimeLimit(int(time_limit_seconds * 1000))
    if fixed is None:
        picks = _add_overhaul_choice(solver, jobs)
        capacity = assumptions.monthly(assumptions.pipeline_capacity, n_months)
        # The least any schedule leaves bounds the nomination from below; the price of take-or-pay
        # gas already paid for pushes it up to the minimum take wherever more is available.
        lowest = assumptions.min_nomination(_least_available(assumptions, n_months))
        nominations = [solver.NumVar(float(lowest[t]), float(capacity[t]), "") for t in months]
        # Billed volume: what is nominated, but never less than the minimum take.
        paid = [solver.NumVar(take_or_pay, solver.infinity(), "") for _ in months]
        available = [capacity[t] - _lost_to_overhauls(jobs, picks, t) for t in months]
        for t in months:
            solver.Add(nominations[t] <= available[t])
            solver.Add(paid[t] >= nominations[t])
        peaking_active = [solver.BoolVar("") for _ in months]
        tie_break = _overhaul_tie_break(jobs, picks)
    else:
        _require_feasible_commitments(fixed, assumptions, n_months)
        # Fixed commitments are constants, which leaves a plain linear program.
        nominations = [float(volume) for volume in fixed.nominations]
        paid = [max(volume, take_or_pay) for volume in nominations]
        peaking_active = [int(active) for active in fixed.peaking_active]
        available = assumptions.pipeline_available(fixed.overhauls, n_months).tolist()
        tie_break = 0

    first_stage_cost = (
        sum(prices[t] * paid[t] for t in months) * MMCF_PRICE_TO_MUSD
        + assumptions.peaking_standby_fee_musd * sum(peaking_active)
    )

    groups = _group_by_capacity(assumptions.states(), n_months)
    blocks = []
    for group in groups:
        supply = group[0]
        state_assumptions = replace(
            assumptions,
            storage_capacity=supply.storage_capacity,
            peaking_capacity=supply.peaking_capacity,
        )
        pipeline_limit = _surge_pipeline_limit(supply, assumptions, available, n_months)
        blocks.append([
            _add_recourse(solver, demand, prices, state_assumptions, nominations, peaking_active, pipeline_limit)
            for demand in demand_scenarios
        ])

    _decide_alike_until_surge_is_known(solver, blocks, assumptions.surge_known_month)
    if service_floor is not None:
        for block in blocks:
            for (variables, _), demand in zip(block, demand_scenarios, strict=True):
                _require_service(solver, variables, demand, service_floor, service_floor_margin)

    probabilities = [sum(state.probability for state in group) for group in groups]
    expected_recourse = sum(
        probability * sum(cost for _, cost in block) * (1 / len(block))
        for probability, block in zip(probabilities, blocks, strict=True)
    )
    solver.Minimize(first_stage_cost + expected_recourse + tie_break)

    parameters = pywraplp.MPSolverParameters()
    parameters.SetDoubleParam(pywraplp.MPSolverParameters.RELATIVE_MIP_GAP, relative_gap)
    status = solver.Solve(parameters)
    if status == pywraplp.Solver.INFEASIBLE and service_floor is not None:
        raise ServiceFloorError(
            f"No plan serves {service_floor:.2%} of demand in every weather year and surge state; "
            "capacity_bound gives the most each case could be served"
        )
    if status == pywraplp.Solver.NOT_SOLVED:
        raise SolveStoppedError("The solver stopped before it found a supply plan or proved there is none")
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError("The supply plan has no solution")
    proven_gap = _relative_gap(solver) if status == pywraplp.Solver.FEASIBLE else 0.0

    if fixed is None:
        chosen = Commitments(
            nominations=np.array([x.solution_value() for x in nominations]),
            peaking_active=np.array([y.solution_value() > 0.5 for y in peaking_active]),
            overhauls=_chosen_overhauls(jobs, picks),
        )
    else:
        chosen = fixed
    first_stage = (
        float(np.dot(prices, np.maximum(chosen.nominations, take_or_pay))) * MMCF_PRICE_TO_MUSD
        + assumptions.peaking_standby_fee_musd * int(chosen.peaking_active.sum())
    )
    block_outcomes = [
        [
            _read_outcome(variables, cost.solution_value() + first_stage, demand)
            for (variables, cost), demand in zip(block, demand_scenarios, strict=True)
        ]
        for block in blocks
    ]
    outcomes = [
        _weighted_mean(list(zip(probabilities, per_state, strict=True)))
        for per_state in zip(*block_outcomes, strict=True)
    ]
    expected_cost = float(np.mean([outcome.total_cost_musd for outcome in outcomes]))
    surge_outcomes = tuple(
        (state, block) for group, block in zip(groups, block_outcomes, strict=True) for state in group
    )
    return SolvedPlan(chosen, expected_cost, outcomes, proven_gap, surge_outcomes)


def _relative_gap(solver: pywraplp.Solver) -> float:
    objective = solver.Objective()
    return abs(objective.Value() - objective.BestBound()) / max(abs(objective.Value()), 1e-9)


def _require_feasible_commitments(
    commitments: Commitments, assumptions: SupplyAssumptions, n_months: int
) -> None:
    """Fixed commitments must do every overhaul, and nominate between each month's minimum take and capacity."""
    due = [job.asset_id for job in assumptions.maintenance]
    scheduled = [overhaul.asset_id for overhaul in commitments.overhauls]
    if scheduled != due:
        raise ValueError(f"Commitments must schedule the overhauls of {due}, got {scheduled}")
    available = assumptions.pipeline_available(commitments.overhauls, n_months)
    min_nomination = assumptions.min_nomination(available)
    tolerance = 1e-6
    below_minimum = commitments.nominations < min_nomination - tolerance
    above_capacity = commitments.nominations > available + tolerance
    if below_minimum.any() or above_capacity.any():
        raise ValueError(
            "Nominations must lie between the pipeline minimum take "
            f"({min_nomination.min():.0f} to {min_nomination.max():.0f}) and capacity "
            f"({available.min():.0f} to {available.max():.0f}) MMcf"
        )


def _read_outcome(variables: _RecourseVariables, total_cost: float, demand: np.ndarray) -> Outcome:
    unserved = np.array([u.solution_value() for u in variables.unserved])
    total_demand = demand.sum()
    served_fraction = 1.0 if total_demand == 0 else 1 - unserved.sum() / total_demand
    return Outcome(
        total_cost_musd=total_cost,
        unserved_mmcf=float(unserved.sum()),
        served_fraction=float(served_fraction),
        shortfall_months=int((unserved > SHORTFALL_TOLERANCE_MMCF).sum()),
        peaking_mmcf=float(sum(p.solution_value() for p in variables.peaking)),
        storage_withdrawn_mmcf=float(sum(w.solution_value() for w in variables.withdraw)),
        surplus_resold_mmcf=float(sum(s.solution_value() for s in variables.surplus)),
        peaking_by_month_mmcf=tuple(p.solution_value() for p in variables.peaking),
    )


def rule_of_thumb_commitments(
    forecast: np.ndarray,
    calendar_months: np.ndarray,
    assumptions: SupplyAssumptions,
    reserve_fraction: float = RULE_RESERVE_FRACTION,
    peaking_months: tuple[int, ...] = (12, 1, 2),
) -> Commitments:
    """A planner's usual plan: buy the forecast plus a reserve, contract peaking in winter.

    Overhauls are done on their usual dates. Nominations are limited to each month's minimum take and
    what the pipeline can deliver around those overhauls.
    """
    overhauls = tuple(job.usual for job in assumptions.maintenance)
    available = assumptions.pipeline_available(overhauls, len(forecast))
    nominations = np.clip(
        forecast * (1 + reserve_fraction), assumptions.min_nomination(available), available
    )
    return Commitments(
        nominations=nominations,
        peaking_active=np.isin(calendar_months, peaking_months),
        overhauls=overhauls,
    )


def evaluate_commitments(
    commitments: Commitments,
    demand: np.ndarray,
    prices: np.ndarray,
    assumptions: SupplyAssumptions,
) -> Outcome:
    """Cost and service when `demand` happens after `commitments` were made."""
    return solve_supply_plan(demand, prices, assumptions, fixed=commitments).outcomes[0]


def perfect_hindsight_outcome(
    demand: np.ndarray, prices: np.ndarray, assumptions: SupplyAssumptions
) -> Outcome:
    """The cheapest possible plan if the demand had been known in advance.

    No real plan can reach this cost, so it is the floor that measures how
    much the uncertainty about demand costs.
    """
    return solve_supply_plan(demand, prices, assumptions).outcomes[0]
