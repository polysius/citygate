"""The artifacts that flow between modules along the wires of a decision graph.

Each module is a set of pure functions plus a thin node adapter. A node reads its
inputs from pins, calls the pure functions, and sets one artifact per output pin.
The run context persists every artifact it sees to the warehouse and records which
artifacts it was computed from, so lineage comes from the graph wiring itself.

An artifact owns its rows: ``tables()`` returns them keyed by warehouse table name
(each prefixed ``art_``). The store adds ``run_id`` and ``artifact_id`` columns.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import ClassVar

import numpy as np
import pandas as pd

MONTHS_PER_PLAN = 12

# The defect classes an inspection photo can show. Vision predicts one of these per photo,
# and the capacity model turns each into a repair time. "clean" means no defect.
DEFECT_CLASSES: tuple[str, ...] = ("clean", "crack", "corrosion", "pitting", "coating_loss", "hotspot")

# The supply resources an asset can hold up. The supply-plan optimiser has one capacity per resource.
RESOURCES: tuple[str, ...] = ("pipeline", "peaking", "storage")


def new_artifact_id() -> str:
    return uuid.uuid4().hex[:12]


def plan_months(start: date) -> tuple[date, ...]:
    """The twelve first-of-month dates of a plan year that begins at ``start``."""
    first = date(start.year, start.month, 1)
    months = []
    for offset in range(MONTHS_PER_PLAN):
        year = first.year + (first.month - 1 + offset) // 12
        month = (first.month - 1 + offset) % 12 + 1
        months.append(date(year, month, 1))
    return tuple(months)


def _require_probabilities_sum_to_one(probabilities: list[float], name: str) -> None:
    if min(probabilities) < 0 or abs(sum(probabilities) - 1.0) > 1e-9:
        raise ValueError(f"{name} probabilities must be non-negative and sum to 1, got {probabilities}")


def _require_columns(frame: pd.DataFrame, columns: tuple[str, ...], what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(f"{what} is missing columns {missing}")


def _require_plan_vector(values: np.ndarray, what: str) -> None:
    if values.shape != (MONTHS_PER_PLAN,):
        raise ValueError(f"{what} must have shape ({MONTHS_PER_PLAN},), got {values.shape}")


@dataclass(frozen=True, eq=False, kw_only=True)
class Artifact:
    """Something one node computed and another node consumes."""

    KIND: ClassVar[str] = "Artifact"
    id: str = field(default_factory=new_artifact_id)

    def tables(self) -> dict[str, pd.DataFrame]:
        raise NotImplementedError


@dataclass(frozen=True)
class Citation:
    """Where a fact came from in a filed document: the page a reader can check."""

    doc_id: str
    page: int
    section: str = ""


# --- Lakehouse -------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, kw_only=True)
class LakehouseBuild(Artifact):
    """The result of loading bronze, cleaning to silver, gating quality and building gold.

    Downstream modules read gold tables from the warehouse. They take this artifact as an input so that
    lineage records which build they read, and so that they fail when no build has run. Exec wires, not
    this input, decide that the build runs first.
    """

    KIND: ClassVar[str] = "LakehouseBuild"
    CHECK_COLUMNS: ClassVar[tuple[str, ...]] = ("source", "check", "passed", "detail")

    batch_id: str
    passed: bool
    checks: pd.DataFrame
    gold_tables: tuple[str, ...]

    def __post_init__(self) -> None:
        _require_columns(self.checks, self.CHECK_COLUMNS, "LakehouseBuild.checks")

    def tables(self) -> dict[str, pd.DataFrame]:
        return {"art_quality_checks": self.checks.assign(batch_id=self.batch_id)}


# --- Forecasting -----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, kw_only=True)
class Forecast(Artifact):
    """A daily send-out forecast with conformal intervals, and the backtest that chose its model."""

    KIND: ClassVar[str] = "Forecast"
    POINT_COLUMNS: ClassVar[tuple[str, ...]] = (
        "target_date", "step", "point", "lower_80", "upper_80", "lower_95", "upper_95",
    )
    BACKTEST_COLUMNS: ClassVar[tuple[str, ...]] = ("model", "horizon_days", "mase", "coverage_80", "folds")

    series_id: str
    champion: str
    points: pd.DataFrame
    backtest: pd.DataFrame
    drift_psi: float

    def __post_init__(self) -> None:
        _require_columns(self.points, self.POINT_COLUMNS, "Forecast.points")
        _require_columns(self.backtest, self.BACKTEST_COLUMNS, "Forecast.backtest")

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "art_forecast_points": self.points.assign(series_id=self.series_id, model=self.champion),
            "art_forecast_backtest": self.backtest.assign(series_id=self.series_id, drift_psi=self.drift_psi),
        }


@dataclass(frozen=True, eq=False, kw_only=True)
class ScenarioSet(Artifact):
    """Monthly demand for the plan year under each historical weather year, in MMcf.

    ``trend_f_per_year`` is the warming trend, in degrees F a year, by which each weather year was moved to the
    plan year's climate, or None when the weather years are replayed as recorded.

    ``reference`` is the same plan year replayed over the default weather window as recorded, set only when this set
    replays other weather years or trends them. Such plans are compared on it. It is not stored in the warehouse.
    """

    KIND: ClassVar[str] = "ScenarioSet"

    months: tuple[date, ...]
    weather_years: tuple[int, ...]
    residential_mmcf: np.ndarray  # (scenarios, 12)
    commercial_mmcf: np.ndarray  # (scenarios, 12)
    trend_f_per_year: float | None = None
    reference: ScenarioSet | None = None

    def __post_init__(self) -> None:
        expected = (len(self.weather_years), MONTHS_PER_PLAN)
        for name in ("residential_mmcf", "commercial_mmcf"):
            if getattr(self, name).shape != expected:
                raise ValueError(f"ScenarioSet.{name} must have shape {expected}")
        if len(self.months) != MONTHS_PER_PLAN:
            raise ValueError("ScenarioSet.months must hold twelve months")

    @property
    def total_mmcf(self) -> np.ndarray:
        return self.residential_mmcf + self.commercial_mmcf

    def tables(self) -> dict[str, pd.DataFrame]:
        rows = [
            {
                "scenario": s,
                "weather_year": year,
                "month": month,
                "residential_mmcf": float(self.residential_mmcf[s, m]),
                "commercial_mmcf": float(self.commercial_mmcf[s, m]),
                "trend_f_per_year": self.trend_f_per_year,
            }
            for s, year in enumerate(self.weather_years)
            for m, month in enumerate(self.months)
        ]
        return {"art_demand_scenarios": pd.DataFrame(rows)}


@dataclass(frozen=True, eq=False, kw_only=True)
class DemandAdjustment(Artifact):
    """Residential demand the recommended efficiency programs are expected to remove, per month."""

    KIND: ClassVar[str] = "DemandAdjustment"
    DETAIL_COLUMNS: ClassVar[tuple[str, ...]] = (
        "month", "offer_category", "expected_enrollments", "reduction_mmcf",
    )

    months: tuple[date, ...]
    residential_reduction_mmcf: np.ndarray  # (12,), never negative
    detail: pd.DataFrame

    def __post_init__(self) -> None:
        _require_plan_vector(self.residential_reduction_mmcf, "DemandAdjustment.residential_reduction_mmcf")
        if (self.residential_reduction_mmcf < 0).any():
            raise ValueError("DemandAdjustment reductions cannot be negative")
        _require_columns(self.detail, self.DETAIL_COLUMNS, "DemandAdjustment.detail")

    def tables(self) -> dict[str, pd.DataFrame]:
        return {"art_demand_adjustment": self.detail}


# --- Supply contracts read from filings ----------------------------------------------------------


@dataclass(frozen=True, eq=False, kw_only=True)
class SupplyTerms(Artifact):
    """The contracted supply resources, as filed in the gas supply plan document.

    Each value carries the page it was read from, so the brief can cite it.
    """

    KIND: ClassVar[str] = "SupplyTerms"
    TERM_NAMES: ClassVar[tuple[str, ...]] = (
        "pipeline_capacity_mmcf",
        "storage_capacity_mmcf",
        "peaking_capacity_mmcf",
        "pipeline_min_take_fraction",
        "storage_injection_fee_per_mcf",
        "storage_withdrawal_fee_per_mcf",
        "peaking_price_multiple",
        "peaking_standby_fee_musd",
        "unserved_penalty_per_mcf",
        "surplus_resale_fraction",
    )

    values: Mapping[str, float]
    citations: Mapping[str, Citation]

    def __post_init__(self) -> None:
        missing = [t for t in self.TERM_NAMES if t not in self.values]
        if missing:
            raise ValueError(f"SupplyTerms is missing terms {missing}")

    def __getitem__(self, term: str) -> float:
        return self.values[term]

    def tables(self) -> dict[str, pd.DataFrame]:
        rows = []
        for term in self.TERM_NAMES:
            citation = self.citations.get(term)
            rows.append({
                "term": term,
                "value": float(self.values[term]),
                "doc_id": citation.doc_id if citation else None,
                "page": citation.page if citation else None,
            })
        return {"art_supply_terms": pd.DataFrame(rows)}


# --- Assets: health, inspections, flood, capacity -----------------------------------------------


@dataclass(frozen=True, eq=False, kw_only=True)
class AssetHealth(Artifact):
    """Remaining useful life and anomaly score for each compressor turbine unit."""

    KIND: ClassVar[str] = "AssetHealth"
    COLUMNS: ClassVar[tuple[str, ...]] = ("asset_id", "predicted_rul_cycles", "anomaly_score", "is_alert")
    METRIC_COLUMNS: ClassVar[tuple[str, ...]] = ("model", "rmse", "nasa_score")

    as_of: date
    frame: pd.DataFrame
    metrics: pd.DataFrame

    def __post_init__(self) -> None:
        _require_columns(self.frame, self.COLUMNS, "AssetHealth.frame")
        _require_columns(self.metrics, self.METRIC_COLUMNS, "AssetHealth.metrics")

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "art_asset_health": self.frame.assign(as_of=self.as_of),
            "art_asset_health_metrics": self.metrics,
        }


@dataclass(frozen=True, eq=False, kw_only=True)
class InspectionFindings(Artifact):
    """The defect class visual search assigns to each inspection photo of an asset."""

    KIND: ClassVar[str] = "InspectionFindings"
    COLUMNS: ClassVar[tuple[str, ...]] = ("image_id", "asset_id", "predicted_class", "confidence")
    METRIC_COLUMNS: ClassVar[tuple[str, ...]] = ("embedder", "recall_at_1", "mean_ap")

    frame: pd.DataFrame
    metrics: pd.DataFrame

    def __post_init__(self) -> None:
        _require_columns(self.frame, self.COLUMNS, "InspectionFindings.frame")
        _require_columns(self.metrics, self.METRIC_COLUMNS, "InspectionFindings.metrics")
        unknown = set(self.frame["predicted_class"]) - set(DEFECT_CLASSES)
        if unknown:
            raise ValueError(f"InspectionFindings has unknown classes {sorted(unknown)}")

    def tables(self) -> dict[str, pd.DataFrame]:
        return {"art_inspection_findings": self.frame, "art_inspection_metrics": self.metrics}


@dataclass(frozen=True, eq=False)
class SurgeFlood:
    """One storm surge the plan year may bring, how likely it is, and the water it leaves (``FloodImpact.COLUMNS``)."""

    surge_m: float
    probability: float
    frame: pd.DataFrame


@dataclass(frozen=True, eq=False, kw_only=True)
class FloodImpact(Artifact):
    """The deepest water a storm surge leaves at each asset site, from the shallow-water solver.

    ``surge_m``, ``storm_month`` and ``frame`` describe a storm that is certain to happen (a what-if);
    without one they are 0, None and dry. ``surge_states`` are the storms the plan weighs, all of them
    in ``risk_month``. Their probabilities sum to 1, and a certain storm is the only state.
    """

    KIND: ClassVar[str] = "FloodImpact"
    COLUMNS: ClassVar[tuple[str, ...]] = ("asset_id", "max_depth_m")

    surge_m: float
    storm_month: date | None
    frame: pd.DataFrame
    risk_month: date | None = None
    surge_states: tuple[SurgeFlood, ...] = ()

    def __post_init__(self) -> None:
        _require_columns(self.frame, self.COLUMNS, "FloodImpact.frame")
        for state in self.surge_states:
            _require_columns(state.frame, self.COLUMNS, "FloodImpact.surge_states.frame")
        if self.surge_states:
            _require_probabilities_sum_to_one([s.probability for s in self.surge_states], "FloodImpact.surge_states")
            if self.risk_month is None:
                raise ValueError("FloodImpact.surge_states need a risk_month")

    def tables(self) -> dict[str, pd.DataFrame]:
        return {"art_flood_impact": self.frame.assign(surge_m=self.surge_m, storm_month=self.storm_month)}


@dataclass(frozen=True, eq=False)
class SurgeCapacity:
    """What is available if one storm surge happens, and how likely that is."""

    surge_m: float
    probability: float
    capacity: Capacity


# The asset_id of the what-if that flood-proofs all sites at once.
EVERY_SITE = "every site"
# The row of SupplyPlan.service_target that protects nothing.
NO_SITE = "no site"


@dataclass(frozen=True, eq=False)
class SiteProtection:
    """The capacity there would be if one site, or ``EVERY_SITE``, could not be flooded."""

    asset_id: str
    resource: str | None  # what the site feeds; None for EVERY_SITE
    capacity: Capacity


@dataclass(frozen=True, eq=False, kw_only=True)
class Capacity(Artifact):
    """The share of each supply resource available in each plan month, after every fixed derate.

    ``maintenance`` holds the jobs whose month is still open, one row each. Their days are not yet taken
    off the monthly shares: the supply plan does that once it has chosen when to do them. A job takes
    ``share`` of its resource for ``duration_days`` in one month from ``earliest_month`` to
    ``latest_month`` (both plan-month indexes, 0 to 11). ``rule_start_day`` is the day of the plan year
    (0 is the first) on which a planner who does not optimise would start it.

    The shares and ``detail`` hold every derate that is certain, including a what-if storm. ``surge_states``
    give the capacity under each storm the plan weighs, all of them in ``risk_month``, the month in which the
    plan learns which one happened. ``without_flood`` is the capacity with no storm at all, which prices what
    the flood risk costs. ``protections`` holds, for each site a surge state with a chance floods, the capacity
    with that site flood-proofed, and then the same for every site at once.
    """

    KIND: ClassVar[str] = "Capacity"
    DETAIL_COLUMNS: ClassVar[tuple[str, ...]] = ("asset_id", "resource", "month", "lost_fraction", "reason")
    MAINTENANCE_COLUMNS: ClassVar[tuple[str, ...]] = (
        "asset_id", "resource", "share", "duration_days", "earliest_month", "latest_month", "rule_start_day",
    )

    months: tuple[date, ...]
    pipeline: np.ndarray  # (12,) in [0, 1]
    peaking: np.ndarray
    storage: np.ndarray
    detail: pd.DataFrame
    maintenance: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=list(Capacity.MAINTENANCE_COLUMNS))
    )
    surge_states: tuple[SurgeCapacity, ...] = ()
    risk_month: date | None = None
    without_flood: Capacity | None = None
    protections: tuple[SiteProtection, ...] = ()

    def __post_init__(self) -> None:
        if self.surge_states:
            _require_probabilities_sum_to_one([s.probability for s in self.surge_states], "Capacity.surge_states")
            if self.without_flood is None:
                raise ValueError("Capacity.surge_states need without_flood to measure their losses against")
            if self.risk_month not in self.months:
                raise ValueError("Capacity.surge_states need a risk_month among the plan months")
        for resource in RESOURCES:
            values = getattr(self, resource)
            _require_plan_vector(values, f"Capacity.{resource}")
            if (values < 0).any() or (values > 1).any():
                raise ValueError(f"Capacity.{resource} must lie in [0, 1]")
        _require_columns(self.detail, self.DETAIL_COLUMNS, "Capacity.detail")
        _require_columns(self.maintenance, self.MAINTENANCE_COLUMNS, "Capacity.maintenance")

    def available(self, resource: str) -> np.ndarray:
        return getattr(self, resource)

    def tables(self) -> dict[str, pd.DataFrame]:
        by_month = pd.DataFrame({
            "month": list(self.months),
            "pipeline": self.pipeline,
            "peaking": self.peaking,
            "storage": self.storage,
        })
        tables = {
            "art_capacity": by_month,
            "art_capacity_derates": self.detail,
            "art_maintenance_jobs": self.maintenance,
        }
        if self.surge_states:
            tables["art_capacity_surge_states"] = self._surge_state_table()
        return tables

    def _surge_state_table(self) -> pd.DataFrame:
        """Each surge state's probability, and the share of each resource it takes away in each month."""
        return pd.concat([
            pd.DataFrame({
                "surge_m": state.surge_m,
                "probability": state.probability,
                "month": list(self.months),
                **{f"{r}_lost": self.without_flood.available(r) - state.capacity.available(r) for r in RESOURCES},
            })
            for state in self.surge_states
        ], ignore_index=True)


# --- Recommendations -----------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, kw_only=True)
class Recommendations(Artifact):
    """Ranked efficiency offers per customer, and the offline metrics of the ranker against baselines."""

    KIND: ClassVar[str] = "Recommendations"
    COLUMNS: ClassVar[tuple[str, ...]] = ("customer_id", "offer_id", "rank", "score", "enroll_probability")
    METRIC_COLUMNS: ClassVar[tuple[str, ...]] = ("model", "recall_at_10", "ndcg_at_10", "mrr", "coverage")

    frame: pd.DataFrame
    metrics: pd.DataFrame

    def __post_init__(self) -> None:
        _require_columns(self.frame, self.COLUMNS, "Recommendations.frame")
        _require_columns(self.metrics, self.METRIC_COLUMNS, "Recommendations.metrics")

    def tables(self) -> dict[str, pd.DataFrame]:
        return {"art_recommendations": self.frame, "art_recsys_metrics": self.metrics}


# --- Decision ------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, kw_only=True)
class SupplyPlan(Artifact):
    """Monthly nominations, peaking contracts and overhaul months that minimise expected cost.

    ``by_month.pipeline_cap_mmcf`` is what the pipeline can deliver once the chosen overhauls are taken off.
    ``maintenance`` states each job's chosen month beside its window and the month the planner's usual date
    falls in, all as first-of-month dates. A job can be moved without leaving its usual month, so
    ``kept_usual_date`` says whether it works the days the usual date would (``rule_start_date``).

    The ``..._without_flood`` columns of ``by_month`` and ``maintenance`` are what the same plan would have
    committed to had no storm been possible, so a reader can see which commitments flood risk moved.

    ``strategy_outcomes`` holds every strategy in every weather year, the probability-weighted mean over the
    surge states; ``strategies`` summarises it. A held-out strategy is costed in the year it was held out.

    The ``reference_...`` columns of ``strategies`` cost each fitted strategy's commitments on the default weather
    window as recorded, so that runs fitted to other windows or to trended years can be compared. Held-out rows
    leave them blank.

    ``site_protection`` re-solves the optimised plan with one flooded site protected, one row per site and one
    for ``EVERY_SITE``. ``value_musd`` is the expected cost that saves in the plan year.

    ``service_target`` re-solves the plan so that every weather year under every surge meets the service target,
    with nothing protected (``NO_SITE``) and with each protection (see planning.value_service_target).

    ``break_even`` holds the smallest moves in capacity or demand that let one plan meet the service target (see
    break_even.break_even_table). It is empty when the optimised plan meets the target.

    ``weather_information`` sets the optimised plan beside a plan for the mean weather and beside perfect
    foresight of the weather year, on the fitted years (see planning.value_weather_information). Its
    ``relative_gap`` says how far from optimal the solver may have left the fit behind each row.
    """

    KIND: ClassVar[str] = "SupplyPlan"
    MONTH_COLUMNS: ClassVar[tuple[str, ...]] = (
        "month", "nomination_mmcf", "peaking_active", "mean_demand_mmcf",
        "pipeline_cap_mmcf", "peaking_cap_mmcf", "storage_cap_mmcf", "citygate_price",
        "nomination_without_flood_mmcf", "peaking_active_without_flood",
        "expected_storage_withdrawn_mmcf", "expected_storage_injected_mmcf",
        "expected_peaking_mmcf", "expected_unserved_mmcf",
    )
    OUTCOME_COLUMNS: ClassVar[tuple[str, ...]] = (
        "scenario", "weather_year", "total_cost_musd", "unserved_mmcf", "served_fraction",
        "peaking_mmcf", "storage_withdrawn_mmcf", "surplus_resold_mmcf",
    )
    STRATEGY_COLUMNS: ClassVar[tuple[str, ...]] = ("strategy", "expected_cost_musd", "served_fraction")
    STRATEGY_OUTCOME_COLUMNS: ClassVar[tuple[str, ...]] = (
        "strategy", "weather_year", "total_cost_musd", "unserved_mmcf", "served_fraction",
    )
    PROTECTION_COLUMNS: ClassVar[tuple[str, ...]] = (
        "asset_id", "resource", "protected_cost_musd", "value_musd", "lowest_served_fraction",
    )
    SERVICE_TARGET_COLUMNS: ClassVar[tuple[str, ...]] = (
        "asset_id", "status", "ceiling_served_fraction", "expected_cost_musd", "added_cost_musd",
        "protection_value_musd", "lowest_served_fraction", "nominated_mmcf", "peaking_months", "overhaul_months",
        "relative_gap",
    )
    BREAK_EVEN_COLUMNS: ClassVar[tuple[str, ...]] = (
        "input", "source", "direction", "ceiling_move", "plan_move", "cost_musd", "added_cost_musd", "relative_gap",
        "status",
    )
    WEATHER_INFORMATION_COLUMNS: ClassVar[tuple[str, ...]] = (
        "plan", "expected_cost_musd", "lowest_served_fraction", "nominated_mmcf", "peaking_months",
        "overhaul_months", "relative_gap",
    )
    MAINTENANCE_COLUMNS: ClassVar[tuple[str, ...]] = (
        "asset_id", "earliest_month", "latest_month", "rule_month", "chosen_month", "share",
        "rule_start_date", "kept_usual_date", "chosen_month_without_flood", "kept_usual_date_without_flood",
    )

    months: tuple[date, ...]
    by_month: pd.DataFrame
    outcomes: pd.DataFrame
    strategies: pd.DataFrame
    strategy_outcomes: pd.DataFrame
    expected_cost_musd: float
    served_fraction: float
    maintenance: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=list(SupplyPlan.MAINTENANCE_COLUMNS))
    )
    # One row per surge state and weather year; `outcomes` holds their probability-weighted mean.
    surge_outcomes: pd.DataFrame = field(default_factory=pd.DataFrame)
    # Empty when the run weighed no surge state.
    site_protection: pd.DataFrame = field(default_factory=pd.DataFrame)
    weather_information: pd.DataFrame = field(default_factory=pd.DataFrame)
    service_target: pd.DataFrame = field(default_factory=pd.DataFrame)
    break_even: pd.DataFrame = field(default_factory=pd.DataFrame)

    def __post_init__(self) -> None:
        _require_columns(self.by_month, self.MONTH_COLUMNS, "SupplyPlan.by_month")
        _require_columns(self.outcomes, self.OUTCOME_COLUMNS, "SupplyPlan.outcomes")
        _require_columns(self.strategies, self.STRATEGY_COLUMNS, "SupplyPlan.strategies")
        _require_columns(self.maintenance, self.MAINTENANCE_COLUMNS, "SupplyPlan.maintenance")
        _require_columns(self.strategy_outcomes, self.STRATEGY_OUTCOME_COLUMNS, "SupplyPlan.strategy_outcomes")
        if not self.site_protection.empty:
            _require_columns(self.site_protection, self.PROTECTION_COLUMNS, "SupplyPlan.site_protection")
        if not self.service_target.empty:
            _require_columns(self.service_target, self.SERVICE_TARGET_COLUMNS, "SupplyPlan.service_target")
        if not self.break_even.empty:
            _require_columns(self.break_even, self.BREAK_EVEN_COLUMNS, "SupplyPlan.break_even")
        if not self.weather_information.empty:
            _require_columns(
                self.weather_information, self.WEATHER_INFORMATION_COLUMNS, "SupplyPlan.weather_information"
            )

    @property
    def nominations_mmcf(self) -> np.ndarray:
        return self.by_month["nomination_mmcf"].to_numpy(dtype=float)

    def tables(self) -> dict[str, pd.DataFrame]:
        tables = {
            "art_supply_plan": self.by_month,
            "art_plan_outcomes": self.outcomes,
            "art_plan_strategies": self.strategies,
            "art_plan_strategy_outcomes": self.strategy_outcomes,
            "art_maintenance_schedule": self.maintenance,
        }
        if not self.surge_outcomes.empty:
            tables["art_plan_surge_outcomes"] = self.surge_outcomes
        if not self.site_protection.empty:
            tables["art_site_protection"] = self.site_protection
        if not self.weather_information.empty:
            tables["art_weather_information"] = self.weather_information
        if not self.service_target.empty:
            tables["art_service_target"] = self.service_target
        if not self.break_even.empty:
            tables["art_break_even"] = self.break_even
        return tables


@dataclass(frozen=True, eq=False, kw_only=True)
class VarianceReport(Artifact):
    """Why last gas year's revenue missed its forecast: weather, volume, mix and price effects."""

    KIND: ClassVar[str] = "VarianceReport"
    COLUMNS: ClassVar[tuple[str, ...]] = (
        "month", "weather_effect_musd", "volume_effect_musd", "mix_effect_musd",
        "price_effect_musd", "total_variance_musd",
    )

    frame: pd.DataFrame

    def __post_init__(self) -> None:
        _require_columns(self.frame, self.COLUMNS, "VarianceReport.frame")

    def tables(self) -> dict[str, pd.DataFrame]:
        return {"art_revenue_variance": self.frame}


# --- Documents and reports -------------------------------------------------------------------------


@dataclass(frozen=True, eq=False, kw_only=True)
class DocIndex(Artifact):
    """Page-cited chunks of every filed document, ready for keyword retrieval."""

    KIND: ClassVar[str] = "DocIndex"
    COLUMNS: ClassVar[tuple[str, ...]] = ("doc_id", "chunk_id", "section", "first_page", "last_page", "text")

    chunks: pd.DataFrame

    def __post_init__(self) -> None:
        _require_columns(self.chunks, self.COLUMNS, "DocIndex.chunks")

    def tables(self) -> dict[str, pd.DataFrame]:
        return {"art_doc_chunks": self.chunks}


@dataclass(frozen=True, eq=False, kw_only=True)
class Brief(Artifact):
    """A self-contained HTML decision brief in which every factual claim links to its evidence."""

    KIND: ClassVar[str] = "Brief"
    COLUMNS: ClassVar[tuple[str, ...]] = ("claim_id", "text", "verdict", "source_kind", "source_ref")

    path: str
    claims: pd.DataFrame

    def __post_init__(self) -> None:
        _require_columns(self.claims, self.COLUMNS, "Brief.claims")

    def tables(self) -> dict[str, pd.DataFrame]:
        return {"art_brief_claims": self.claims.assign(path=self.path)}


ARTIFACT_KINDS: dict[str, type[Artifact]] = {
    cls.KIND: cls
    for cls in (
        LakehouseBuild, Forecast, ScenarioSet, DemandAdjustment, SupplyTerms, AssetHealth,
        InspectionFindings, FloodImpact, Capacity, Recommendations, SupplyPlan, VarianceReport,
        DocIndex, Brief,
    )
}
