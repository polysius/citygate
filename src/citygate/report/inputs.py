"""What the brief is built from: every artifact a run produces, and the facts about the run itself."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from citygate.core.catalog import SOURCES
from citygate.core.contracts import (
    AssetHealth,
    Capacity,
    DemandAdjustment,
    FloodImpact,
    Forecast,
    InspectionFindings,
    Recommendations,
    ScenarioSet,
    SupplyPlan,
    SupplyTerms,
    VarianceReport,
)
from citygate.core.warehouse import Warehouse
from citygate.report.evidence import sql_literal

# Daily send-out is a gold table rather than a raw source, so it is not in SOURCES.
SENDOUT_SOURCE = "sendout_daily"


def default_source_provenance() -> dict[str, str]:
    """Provenance of every source the twin loads, from the catalog, plus the derived daily send-out."""
    provenance = {source.name: source.provenance.value for source in SOURCES}
    provenance[SENDOUT_SOURCE] = "derived"
    return provenance


@dataclass(frozen=True)
class BriefArtifacts:
    plan: SupplyPlan
    forecast: Forecast
    scenarios: ScenarioSet
    capacity: Capacity
    adjustment: DemandAdjustment
    terms: SupplyTerms
    health: AssetHealth
    findings: InspectionFindings
    flood: FloodImpact
    recommendations: Recommendations
    variance: VarianceReport


@dataclass(frozen=True)
class PlanSnapshot:
    """What one run planned and was given, as far as two runs are compared."""

    run_id: str
    variables: Mapping[str, object]
    by_month: pd.DataFrame
    maintenance: pd.DataFrame
    strategy_outcomes: pd.DataFrame
    surge_outcomes: pd.DataFrame


def previous_run_sql(run_id: str, graph_name: str) -> str:
    """The latest run of the same graph that started before ``run_id`` and wrote a plan."""
    return (
        "SELECT r.run_id AS value\nFROM runs AS r\n"
        f"WHERE r.graph = {sql_literal(graph_name)}\n"
        f"  AND r.started_at < (SELECT started_at FROM runs WHERE run_id = {sql_literal(run_id)})\n"
        "  AND EXISTS (SELECT 1 FROM art_supply_plan AS p WHERE p.run_id = r.run_id)\n"
        "ORDER BY r.started_at DESC\nLIMIT 1"
    )


def read_previous_run(warehouse: Warehouse, run_id: str, graph_name: str) -> PlanSnapshot | None:
    """The plan of the run before ``run_id``, or None when the warehouse holds none."""
    if not warehouse.has_table("art_supply_plan"):
        return None
    found = warehouse.query(previous_run_sql(run_id, graph_name))
    if found.empty:
        return None
    previous_id = str(found["value"].iloc[0])

    def rows(table: str) -> pd.DataFrame:
        # A table no run has needed yet, such as surge outcomes, does not exist.
        if not warehouse.has_table(table):
            return pd.DataFrame()
        return warehouse.query(f"SELECT * FROM {table} WHERE run_id = ?", [previous_id])

    variables = warehouse.query("SELECT variables_json FROM runs WHERE run_id = ?", [previous_id])
    return PlanSnapshot(
        run_id=previous_id,
        variables=json.loads(variables["variables_json"].iloc[0]),
        by_month=rows("art_supply_plan"),
        maintenance=rows("art_maintenance_schedule"),
        strategy_outcomes=rows("art_plan_strategy_outcomes"),
        surge_outcomes=rows("art_plan_surge_outcomes"),
    )


@dataclass(frozen=True)
class BriefContext:
    run_id: str
    graph_name: str
    as_of: date
    variables: Mapping[str, object] = field(default_factory=dict)
    source_provenance: Mapping[str, str] = field(default_factory=default_source_provenance)
    previous_run: PlanSnapshot | None = None
