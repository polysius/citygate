"""What the brief is built from: every artifact a run produces, and the facts about the run itself."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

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
class BriefContext:
    run_id: str
    graph_name: str
    as_of: date
    variables: Mapping[str, object] = field(default_factory=dict)
    source_provenance: Mapping[str, str] = field(default_factory=default_source_provenance)
