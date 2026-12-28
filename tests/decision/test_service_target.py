"""The service-target study at its edges: it must agree with the strict verdict used everywhere else."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.core.contracts import NO_SITE, Capacity, SupplyPlan, SupplyTerms, SurgeCapacity, plan_months
from citygate.decision import assumptions
from citygate.decision.optimisation import SolveStoppedError, solve_supply_plan
from citygate.decision.planning import (
    CEILING_SHORT,
    SERVICE_TARGET,
    TARGET_MET,
    UNDECIDED,
    assumptions_from_terms,
    lowest_served_fraction,
    value_service_target,
)
from citygate.world.fleet import FILED_SUPPLY_TERMS

MONTHS = plan_months(date(2026, 9, 1))  # September to August
JANUARY = 4
PRICES = np.full(12, 5.0)
FLAT_DEMAND = np.full((2, 12), 100.0)


def terms(**changes: float) -> SupplyTerms:
    return SupplyTerms(values={**FILED_SUPPLY_TERMS, **changes}, citations={})


def capacity(**extra) -> Capacity:
    full = {resource: np.ones(12) for resource in ("pipeline", "peaking", "storage")}
    detail = pd.DataFrame(columns=list(Capacity.DETAIL_COLUMNS))
    return Capacity(months=MONTHS, detail=detail, **full, **extra)


def pipeline_only(pipeline_mmcf: float) -> SupplyTerms:
    return terms(
        pipeline_capacity_mmcf=pipeline_mmcf, storage_capacity_mmcf=0.0, peaking_capacity_mmcf=0.0,
    )


def study_row(demand: np.ndarray, filed: SupplyTerms, time_limit_seconds: float | None = None) -> pd.Series:
    study = value_service_target(
        demand, MONTHS, PRICES, filed, capacity(), expected_cost_musd=0.0,
        time_limit_seconds=time_limit_seconds,
    )
    assert list(study.columns) == list(SupplyPlan.SERVICE_TARGET_COLUMNS)
    return study.set_index("asset_id").loc[NO_SITE]


@pytest.mark.parametrize("pipeline_mmcf", [98.0, 98.00005])
def test_an_optimised_plan_that_only_just_meets_the_target_is_met_in_the_study_too(pipeline_mmcf):
    filed = pipeline_only(pipeline_mmcf)
    optimised = solve_supply_plan(FLAT_DEMAND, PRICES, assumptions_from_terms(filed, capacity()))
    assert lowest_served_fraction(optimised) >= SERVICE_TARGET

    row = study_row(FLAT_DEMAND, filed)

    assert row["status"] == TARGET_MET
    assert row["lowest_served_fraction"] >= SERVICE_TARGET
    assert row["expected_cost_musd"] == pytest.approx(optimised.expected_cost_musd)
    assert row["relative_gap"] == optimised.relative_gap


@pytest.mark.parametrize("peaking_mmcf", [54.0, 54.0000065])
def test_a_plan_that_must_pay_to_only_just_meet_the_target_is_found(peaking_mmcf):
    """A rare cold January that the cheapest plan leaves short, and peaking can only just cover."""
    mild, cold = np.full(12, 100.0), np.full(12, 100.0)
    cold[JANUARY] = 200.0
    demand = np.array([mild] * 9 + [cold])
    filed = terms(
        pipeline_capacity_mmcf=120.0, storage_capacity_mmcf=0.0, peaking_capacity_mmcf=peaking_mmcf,
        peaking_standby_fee_musd=50.0, unserved_penalty_per_mcf=20.0,
    )
    optimised = solve_supply_plan(demand, PRICES, assumptions_from_terms(filed, capacity()))
    assert lowest_served_fraction(optimised) < SERVICE_TARGET

    row = study_row(demand, filed)

    assert row["status"] == TARGET_MET
    assert row["lowest_served_fraction"] >= SERVICE_TARGET
    assert row["expected_cost_musd"] > optimised.expected_cost_musd


def test_a_ceiling_a_hair_below_the_target_is_ceiling_short():
    row = study_row(FLAT_DEMAND, pipeline_only(97.9995))

    assert row["ceiling_served_fraction"] < SERVICE_TARGET
    assert row["status"] == CEILING_SHORT
    assert pd.isna(row["expected_cost_musd"])
    assert pd.isna(row["relative_gap"])


def test_a_solve_stopped_without_a_plan_or_a_proof_is_undecided():
    demand = 100.0 * (1 + np.random.default_rng(7).uniform(-0.2, 0.2, size=(30, 12)))
    states = (SurgeCapacity(0.0, 0.9, capacity()), SurgeCapacity(3.0, 0.1, capacity()))
    at_risk = capacity(surge_states=states, risk_month=MONTHS[JANUARY], without_flood=capacity())
    filed = terms(pipeline_capacity_mmcf=130.0, storage_capacity_mmcf=100.0, peaking_capacity_mmcf=40.0)

    study = value_service_target(
        demand, MONTHS, PRICES, filed, at_risk, expected_cost_musd=0.0, time_limit_seconds=0.001
    )

    row = study.set_index("asset_id").loc[NO_SITE]
    assert row["status"] == UNDECIDED
    assert pd.isna(row["expected_cost_musd"])
    assert pd.isna(row["added_cost_musd"])


def solver_that_times_out_on(monkeypatch, stops) -> None:
    """The plan search runs out of time on every attempt whose options ``stops`` accepts."""

    def solve(demand, prices, supply, **options):
        if stops(options):
            raise SolveStoppedError("time limit")
        return solve_supply_plan(demand, prices, supply, **options)

    monkeypatch.setattr(assumptions, "solve_supply_plan", solve)


def test_a_time_out_on_one_attempt_leaves_the_next_to_settle_the_row(monkeypatch):
    solver_that_times_out_on(monkeypatch, lambda options: "service_floor" in options)

    row = study_row(FLAT_DEMAND, pipeline_only(120.0))

    assert row["status"] == TARGET_MET


@pytest.mark.parametrize(
    "stops",
    [lambda options: True, lambda options: options != {"service_floor": SERVICE_TARGET}],
    ids=["every attempt", "both attempts that could pass"],
)
def test_the_row_is_undecided_when_no_attempt_finds_a_plan_and_one_timed_out(monkeypatch, stops):
    # The best this pipeline serves is within the floor's margin of the target, so the first attempt proves nothing.
    solver_that_times_out_on(monkeypatch, stops)
    pipeline_mmcf = 100.0 * (SERVICE_TARGET + 5e-7)

    row = study_row(FLAT_DEMAND, pipeline_only(pipeline_mmcf))

    assert row["status"] == UNDECIDED


def test_a_proof_that_no_plan_exists_outlasts_an_earlier_time_out(monkeypatch):
    solver_that_times_out_on(monkeypatch, lambda options: options == {"service_floor": SERVICE_TARGET})
    # A ceiling just under the target, close enough that the study still searches, so no plan can pass.
    pipeline_mmcf = 100.0 * (SERVICE_TARGET - 2e-6)

    row = study_row(FLAT_DEMAND, pipeline_only(pipeline_mmcf))

    assert row["status"] == CEILING_SHORT
