"""What each folded model's errors cost the supply decision.

Two models feed capacity: the turbine RUL model dates the overhauls, and the inspection embedder names
the defects that take assets out for repair. Each is judged by one figure: plan on the capacity the
model reports, cost those commitments on the capacity the world's truth gives, and subtract the cost of
the plan fitted on the truth. One model is varied at a time, with the other held at the truth.

Every cost is the expected cost on the fitted weather years, over every surge state.

What stands on true capacity
----------------------------
* Nominations and peaking contracts stay as committed. Gas nominated above what the true pipeline can
  carry is paid for and not received, as when a surge cuts the pipeline after the nomination.
* Overhaul timing: a chosen overhaul month stays as committed (starting on its first day, or on the usual
  date if the plan kept that), and a unit that reaches its true end of life first is out from then until
  the overhaul ends. A unit that fails with no overhaul committed is out for 21 days from its true end of
  life, the length of a planned one. A missed failure has no penalty of its own: it costs what losing
  those days costs, including gas already nominated that the pipeline can no longer carry.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from citygate.assets.baselines import GRADIENT_BOOSTING, LINEAR
from citygate.assets.capacity import OVERHAUL_DAYS, build_capacity, end_of_life_days, usual_overhaul_starts
from citygate.assets.health import predict_health, train_health
from citygate.assets.preprocess import RUL_CAP
from citygate.core.contracts import (
    AssetHealth,
    Capacity,
    FloodImpact,
    InspectionFindings,
    SupplyTerms,
)
from citygate.core.plan import plan_year
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.decision.maintenance import OverhaulJob, overhaul_over_days
from citygate.decision.nodes import PLAN_TIME_LIMIT_SECONDS
from citygate.decision.optimisation import (
    MMCF_PRICE_TO_MUSD,
    Commitments,
    SolvedPlan,
    solve_supply_plan,
)
from citygate.decision.planning import assumptions_from_terms, citygate_prices_for_plan, lowest_served_fraction
from citygate.decision.sensitivity import PlanInputs
from citygate.hazard.nodes import flood_impact
from citygate.pipeline import VARIABLES
from citygate.vision.embedders import ColourHistogramEmbedder, HandcraftedEmbedder, RawPixelEmbedder
from citygate.vision.nodes import inspect_photos

INSPECTION = "inspection"
TURBINE = "turbine"
TRUTH = "truth"
COLUMNS = ("kind", "model", "expected_cost_musd", "added_cost_musd", "lowest_served_fraction", "relative_gap")


@dataclass(frozen=True)
class AssetReading:
    """What is known, or believed, about the state of the assets."""

    health: AssetHealth
    findings: InspectionFindings


@dataclass(frozen=True)
class Decision:
    """Everything the supply decision rests on except the state of the assets."""

    assets: pd.DataFrame  # asset_id, resource, capacity_share
    months: tuple[date, ...]
    flood: FloodImpact
    terms: SupplyTerms
    demand: np.ndarray  # (weather years, 12), after the efficiency programs
    prices: np.ndarray  # (12,)

    def capacity(self, reading: AssetReading) -> Capacity:
        return build_capacity(self.assets, self.months, reading.health, reading.findings, self.flood)


@dataclass(frozen=True)
class CommittedPlan:
    """A plan's commitments, with each overhaul as the day it starts."""

    commitments: Commitments
    overdue: frozenset[str]  # units overhauled from day 0, which no plan can move
    overhaul_starts: Mapping[str, int]  # the other overhauls, by asset id
    relative_gap: float


def commit_plan(decision: Decision, reading: AssetReading) -> CommittedPlan:
    """The optimised plan of a planner who takes ``reading`` for the truth."""
    capacity = decision.capacity(reading)
    plan = solve_supply_plan(
        decision.demand,
        decision.prices,
        assumptions_from_terms(decision.terms, capacity),
        time_limit_seconds=PLAN_TIME_LIMIT_SECONDS,
    )
    usual_day = dict(zip(capacity.maintenance["asset_id"], capacity.maintenance["rule_start_day"], strict=True))
    starts = {
        overhaul.asset_id: int(usual_day[overhaul.asset_id]) if overhaul.on_usual_dates
        else (decision.months[overhaul.start_month] - decision.months[0]).days
        for overhaul in plan.commitments.overhauls
    }
    overdue = frozenset(
        asset_id for asset_id, day in usual_overhaul_starts(reading.health, decision.months).items() if day == 0
    )
    return CommittedPlan(plan.commitments, overdue, starts, plan.relative_gap)


def overhaul_work(committed_start: int | None, true_end_of_life: int | None) -> tuple[int, int] | None:
    """``(first day, days out)`` for one unit's overhaul in the world as it is, or None if it needs none.

    Both arguments are days of the plan year, None when no overhaul is committed or the unit outlasts it.
    """
    if committed_start is None:
        return None if true_end_of_life is None else (true_end_of_life, OVERHAUL_DAYS)
    first_day = committed_start if true_end_of_life is None else min(committed_start, true_end_of_life)
    return first_day, committed_start + OVERHAUL_DAYS - first_day


def cost_on_truth(decision: Decision, plan: CommittedPlan, truth: AssetReading) -> SolvedPlan:
    """What the committed plan costs and serves when the assets are in the state ``truth`` says."""
    capacity = decision.capacity(AssetReading(_overdue_only(truth.health, plan.overdue), truth.findings))
    contracted = decision.terms["pipeline_capacity_mmcf"]
    end_of_life = end_of_life_days(truth.health, decision.months)
    overhauls = []
    for asset in decision.assets.itertuples():
        if asset.asset_id in plan.overdue:
            continue  # already off the capacity, and under way before any unit can fail
        work = overhaul_work(plan.overhaul_starts.get(asset.asset_id), end_of_life.get(asset.asset_id))
        if work is not None:
            overhauls.append(
                overhaul_over_days(capacity, contracted, asset.asset_id, asset.capacity_share, *work)
            )
    assumptions = replace(
        assumptions_from_terms(decision.terms, capacity),
        maintenance=tuple(OverhaulJob(o.asset_id, o, (o,)) for o in overhauls),
    )

    nominated = plan.commitments.nominations
    available = assumptions.pipeline_available(tuple(overhauls), len(decision.months))
    received = np.clip(nominated, assumptions.min_nomination(available), available)
    solved = solve_supply_plan(
        decision.demand,
        decision.prices,
        assumptions,
        fixed=Commitments(received, plan.commitments.peaking_active, tuple(overhauls)),
    )

    take_or_pay = assumptions.take_or_pay_mmcf()
    paid_and_not_received = np.maximum(nominated, take_or_pay) - np.maximum(received, take_or_pay)
    stranded_musd = float(np.dot(decision.prices, paid_and_not_received)) * MMCF_PRICE_TO_MUSD
    return replace(solved, expected_cost_musd=solved.expected_cost_musd + stranded_musd)


def _overdue_only(health: AssetHealth, overdue: frozenset[str]) -> AssetHealth:
    """``health`` with the ``overdue`` units at their end of life and no other overhaul due.

    The anomaly alerts stay, so capacity built from it has every outage but the movable overhauls.
    """
    rul = np.where(health.frame["asset_id"].isin(overdue), 0.0, RUL_CAP)  # the cap outlasts the plan year
    return replace(health, frame=health.frame.assign(predicted_rul_cycles=rul))


def value_views(decision: Decision, truth: AssetReading, views: Mapping[tuple[str, str], AssetReading]) -> pd.DataFrame:
    """One row per ``(kind, model)`` view, and one per kind for the truth itself (``COLUMNS``)."""
    truth_plan = commit_plan(decision, truth)
    reference = cost_on_truth(decision, truth_plan, truth)
    rows = []
    for (kind, model), reading in views.items():
        plan = commit_plan(decision, reading)
        scored = cost_on_truth(decision, plan, truth)
        rows.append((
            kind, model, scored.expected_cost_musd, scored.expected_cost_musd - reference.expected_cost_musd,
            lowest_served_fraction(scored), plan.relative_gap,
        ))
    for kind in dict.fromkeys(kind for kind, _ in views):
        rows.append((
            kind, TRUTH, reference.expected_cost_musd, 0.0, lowest_served_fraction(reference),
            truth_plan.relative_gap,
        ))
    return pd.DataFrame(rows, columns=list(COLUMNS))


# --- Rebuilding one run's inputs ----------------------------------------------------------------


def value_models(warehouse: Warehouse, run_id: str, settings: Settings) -> pd.DataFrame:
    """``value_views`` for the run ``run_id``, whose warehouse and photos are under ``settings``."""
    decision = decision_of(warehouse, run_id)
    stored = stored_reading(warehouse, run_id)
    predicted, default_findings = stored.health, stored.findings
    truth = AssetReading(_true_health(warehouse, predicted), _true_findings(warehouse, default_findings))

    inspection_findings = {
        HandcraftedEmbedder.name: default_findings,
        ColourHistogramEmbedder.name: _findings_of(warehouse, settings, ColourHistogramEmbedder()),
        RawPixelEmbedder.name: _findings_of(warehouse, settings, RawPixelEmbedder()),
    }
    turbine_health = {
        GRADIENT_BOOSTING: predicted,
        LINEAR: _linear_health(warehouse, settings.seed, predicted),
    }
    views = {
        **{(INSPECTION, name): replace(truth, findings=found) for name, found in inspection_findings.items()},
        **{(TURBINE, name): replace(truth, health=health) for name, health in turbine_health.items()},
    }
    return value_views(decision, truth, views)


def plan_inputs_of(warehouse: Warehouse, run_id: str) -> PlanInputs:
    """What the supply plan of the run ``run_id`` was fitted from."""
    decision = decision_of(warehouse, run_id)
    return PlanInputs(
        months=decision.months,
        demand_before_programs=_demand_before_programs(warehouse, run_id),
        program_reduction=_program_reduction(warehouse, run_id),
        prices=decision.prices,
        terms=decision.terms,
        capacity=decision.capacity(stored_reading(warehouse, run_id)),
    )


def _rows(warehouse: Warehouse, table: str, run_id: str) -> pd.DataFrame:
    return warehouse.query(f"SELECT * FROM {table} WHERE run_id = ?", [run_id])


def stored_reading(warehouse: Warehouse, run_id: str) -> AssetReading:
    """The state of the assets as the run ``run_id`` read it."""
    stored_health = _rows(warehouse, "art_asset_health", run_id)
    predicted = AssetHealth(
        as_of=pd.Timestamp(stored_health["as_of"].iloc[0]).date(),
        frame=stored_health[list(AssetHealth.COLUMNS)],
        metrics=_rows(warehouse, "art_asset_health_metrics", run_id),
    )
    findings = InspectionFindings(
        frame=_rows(warehouse, "art_inspection_findings", run_id)[list(InspectionFindings.COLUMNS)],
        metrics=_rows(warehouse, "art_inspection_metrics", run_id),
    )
    return AssetReading(predicted, findings)


def decision_of(warehouse: Warehouse, run_id: str) -> Decision:
    months = plan_year(warehouse)
    demand = _demand_before_programs(warehouse, run_id) - _program_reduction(warehouse, run_id)
    terms = _rows(warehouse, "art_supply_terms", run_id)

    stored_variables = warehouse.query("SELECT variables_json FROM runs WHERE run_id = ?", [run_id])
    defaults = {name: default for name, (_, default, _) in VARIABLES.items()}
    variables = defaults | json.loads(stored_variables["variables_json"].iloc[0])
    sites = warehouse.query("SELECT asset_id, x_km, y_km, elevation_m FROM dim_asset")

    gas_monthly = warehouse.query("SELECT month, citygate_price FROM fct_gas_monthly ORDER BY month")
    return Decision(
        assets=warehouse.query("SELECT asset_id, resource, capacity_share FROM dim_asset"),
        months=months,
        flood=flood_impact(
            sites,
            months[int(variables["storm_month_index"])],
            float(variables["storm_surge_m"]),
            float(variables["flood_risk_scale"]),
        ),
        terms=SupplyTerms(values=dict(zip(terms["term"], terms["value"], strict=True)), citations={}),
        demand=np.maximum(demand, 0.0),
        prices=citygate_prices_for_plan(gas_monthly, months),
    )


def _demand_before_programs(warehouse: Warehouse, run_id: str) -> np.ndarray:
    """(weather years, 12) MMcf."""
    scenarios = _rows(warehouse, "art_demand_scenarios", run_id)
    total = scenarios["residential_mmcf"] + scenarios["commercial_mmcf"]
    return scenarios.assign(total=total).pivot(index="scenario", columns="month", values="total").to_numpy()


def _program_reduction(warehouse: Warehouse, run_id: str) -> np.ndarray:
    """(12,) MMcf the efficiency programs remove from each plan month."""
    adjustment = _rows(warehouse, "art_demand_adjustment", run_id)
    return adjustment.groupby("month")["reduction_mmcf"].sum().to_numpy()


def _true_health(warehouse: Warehouse, predicted: AssetHealth) -> AssetHealth:
    """The run's health with each unit's true remaining life. The anomaly alerts have no truth to replace them."""
    truth = warehouse.query("SELECT unit_id, true_rul_cycles FROM eval_sensor_truth").set_index("unit_id")
    rul = predicted.frame["asset_id"].map(truth["true_rul_cycles"])
    return replace(predicted, frame=predicted.frame.assign(predicted_rul_cycles=rul))


def _true_findings(warehouse: Warehouse, predicted: InspectionFindings) -> InspectionFindings:
    truth = warehouse.query("SELECT image_id, true_class FROM eval_inspection_truth").set_index("image_id")
    frame = predicted.frame.assign(
        predicted_class=predicted.frame["image_id"].map(truth["true_class"]), confidence=1.0
    )
    return replace(predicted, frame=frame)


def _findings_of(warehouse: Warehouse, settings: Settings, embedder) -> InspectionFindings:
    inspections = warehouse.query("SELECT image_id, asset_id, path FROM fct_inspections ORDER BY image_id")
    library = warehouse.query("SELECT image_id, label, path FROM dim_defect_library ORDER BY image_id")
    return inspect_photos(inspections, library, settings, embedders=(embedder,))


def _linear_health(warehouse: Warehouse, seed: int, predicted: AssetHealth) -> AssetHealth:
    """The run's health with the linear model's remaining lives, fitted as the run fitted its models."""
    readings = warehouse.query("SELECT * FROM fct_sensor_readings")
    trained = train_health(readings[readings["fleet"] == "history"], seed)
    frame = predict_health(trained, readings[readings["fleet"] == "current"], rul_model=LINEAR)
    return replace(predicted, frame=frame)
