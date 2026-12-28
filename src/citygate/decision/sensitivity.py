"""Which input moves the supply plan most: each one is stepped down and up, and the optimised plan re-fitted.

Every fit is the plan of a planner who holds the moved value to be true, so a cost here includes what
re-planning saves. The steps are the same relative size for every input. They probe how much each input
matters and say nothing about how uncertain it is.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np
import pandas as pd

from citygate.core.contracts import Capacity, SupplyTerms, SurgeCapacity
from citygate.decision.assumptions import assumptions_from_terms, lowest_served_fraction
from citygate.decision.optimisation import SolvedPlan, SupplyAssumptions, solve_supply_plan

STEP = 0.10
BASELINE = "baseline"
REAL = "real"
SYNTHETIC = "synthetic"
# A month's nomination has changed when it differs from the baseline's by more than this share of it.
NOMINATION_CHANGE_SHARE = 0.01
# Smaller differences are solver noise, which matters where the baseline nominates next to nothing.
NOMINATION_NOISE_MMCF = 0.5
# Take-or-pay is owed on this input, so it can raise cost both ways; RESULTS explains that by name.
PIPELINE_CAPACITY = "Pipeline capacity"
COLUMNS = (
    "input", "source", "step", "expected_cost_musd", "lowest_served_fraction", "peaking_added", "peaking_dropped",
    "overhauls_moved", "nomination_months_moved", "relative_gap",
)


@dataclass(frozen=True)
class PlanInputs:
    """What one run's supply plan is fitted from."""

    months: tuple[date, ...]
    demand_before_programs: np.ndarray  # (weather years, 12) MMcf
    program_reduction: np.ndarray  # (12,) MMcf the efficiency programs remove
    prices: np.ndarray  # (12,) $/Mcf
    terms: SupplyTerms
    capacity: Capacity
    # Operating limits that replace the defaults of SupplyAssumptions, by field name.
    operating_limits: Mapping[str, float] = field(default_factory=dict)

    def demand(self) -> np.ndarray:
        return np.maximum(self.demand_before_programs - self.program_reduction, 0.0)

    def assumptions(self) -> SupplyAssumptions:
        return replace(assumptions_from_terms(self.terms, self.capacity), **self.operating_limits)


@dataclass(frozen=True)
class MovableInput:
    """One input of the plan, and how to multiply it by a factor."""

    name: str
    source: str  # REAL or SYNTHETIC data
    scaled: Callable[[PlanInputs, float], PlanInputs]


def _term(name: str, label: str) -> MovableInput:
    def scaled(inputs: PlanInputs, factor: float) -> PlanInputs:
        values = {**inputs.terms.values, name: inputs.terms[name] * factor}
        return replace(inputs, terms=replace(inputs.terms, values=values))

    return MovableInput(label, SYNTHETIC, scaled)


def _operating_limit(name: str, label: str) -> MovableInput:
    def scaled(inputs: PlanInputs, factor: float) -> PlanInputs:
        value = getattr(inputs.assumptions(), name) * factor
        return replace(inputs, operating_limits={**inputs.operating_limits, name: value})

    return MovableInput(label, SYNTHETIC, scaled)


def _with_surge_chances_scaled(inputs: PlanInputs, factor: float) -> PlanInputs:
    """Every surge's chance multiplied by ``factor``, as the graph's ``flood_risk_scale`` does.

    The calm state takes the remainder. A storm that is certain has no chance to move.
    """
    states = inputs.capacity.surge_states
    if not any(state.surge_m == 0 for state in states):
        return inputs
    surge_chance = sum(state.probability for state in states if state.surge_m > 0)

    def moved(state: SurgeCapacity) -> SurgeCapacity:
        probability = state.probability * factor if state.surge_m > 0 else 1.0 - surge_chance * factor
        return replace(state, probability=probability)

    return replace(inputs, capacity=replace(inputs.capacity, surge_states=tuple(moved(s) for s in states)))


INPUTS: tuple[MovableInput, ...] = (
    MovableInput(
        "Citygate price level", REAL, lambda inputs, factor: replace(inputs, prices=inputs.prices * factor)
    ),
    MovableInput(
        "Demand level", REAL,
        lambda inputs, factor: replace(inputs, demand_before_programs=inputs.demand_before_programs * factor),
    ),
    MovableInput(
        "Efficiency program savings", SYNTHETIC,
        lambda inputs, factor: replace(inputs, program_reduction=inputs.program_reduction * factor),
    ),
    MovableInput("Storm surge probabilities", SYNTHETIC, _with_surge_chances_scaled),
    _term("pipeline_capacity_mmcf", PIPELINE_CAPACITY),
    _term("storage_capacity_mmcf", "Storage capacity"),
    _term("peaking_capacity_mmcf", "Peaking capacity"),
    _term("pipeline_min_take_fraction", "Pipeline take-or-pay share"),
    _term("storage_injection_fee_per_mcf", "Storage injection fee"),
    _term("storage_withdrawal_fee_per_mcf", "Storage withdrawal fee"),
    _term("peaking_price_multiple", "Peaking price multiple"),
    _term("peaking_standby_fee_musd", "Peaking standby fee"),
    _term("unserved_penalty_per_mcf", "Unserved demand penalty"),
    _term("surplus_resale_fraction", "Surplus resale share"),
    _operating_limit("storage_start_fraction", "Storage fill at the start"),
    _operating_limit("storage_injection_limit_fraction", "Storage injection limit"),
    _operating_limit("storage_withdrawal_limit_fraction", "Storage withdrawal limit"),
)


def sensitivity_table(
    inputs: PlanInputs,
    movable: tuple[MovableInput, ...] = INPUTS,
    step: float = STEP,
    time_limit_seconds: float | None = None,
) -> pd.DataFrame:
    """The baseline's row, then one row for each input moved down and one for it moved up (``COLUMNS``).

    ``step`` is the row's relative move, 0 for the baseline. The commitment columns compare with the baseline.
    """
    baseline = _fit(inputs, time_limit_seconds)
    rows = [_row(BASELINE, "", 0.0, inputs, baseline, baseline)]
    for moved_input in movable:
        for signed_step in (-step, step):
            fitted = _fit(moved_input.scaled(inputs, 1 + signed_step), time_limit_seconds)
            rows.append(_row(moved_input.name, moved_input.source, signed_step, inputs, fitted, baseline))
    return pd.DataFrame(rows, columns=list(COLUMNS))


def _fit(inputs: PlanInputs, time_limit_seconds: float | None) -> SolvedPlan:
    return solve_supply_plan(
        inputs.demand(), inputs.prices, inputs.assumptions(), time_limit_seconds=time_limit_seconds
    )


def _row(name: str, source: str, step: float, inputs: PlanInputs, plan: SolvedPlan, baseline: SolvedPlan) -> tuple:
    now, before = plan.commitments, baseline.commitments
    return (
        name,
        source,
        step,
        plan.expected_cost_musd,
        lowest_served_fraction(plan),
        _months_where(inputs.months, now.peaking_active & ~before.peaking_active),
        _months_where(inputs.months, before.peaking_active & ~now.peaking_active),
        _overhauls_moved(plan, baseline),
        _nomination_months_moved(now.nominations, before.nominations),
        plan.relative_gap,
    )


def _months_where(months: tuple[date, ...], flags: np.ndarray) -> tuple[date, ...]:
    return tuple(month for month, flag in zip(months, flags, strict=True) if flag)


def _overhauls_moved(plan: SolvedPlan, baseline: SolvedPlan) -> tuple[str, ...]:
    """The units whose overhaul changes month, or moves on or off the usual dates."""
    return tuple(
        now.asset_id
        for now, before in zip(plan.commitments.overhauls, baseline.commitments.overhauls, strict=True)
        if (now.start_month, now.on_usual_dates) != (before.start_month, before.on_usual_dates)
    )


def _nomination_months_moved(nominations: np.ndarray, baseline: np.ndarray) -> int:
    allowed = np.maximum(NOMINATION_CHANGE_SHARE * baseline, NOMINATION_NOISE_MMCF)
    return int((np.abs(nominations - baseline) > allowed).sum())
