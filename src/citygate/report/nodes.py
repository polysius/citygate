"""The node that writes the decision brief at the end of a run."""

from __future__ import annotations

import re
from pathlib import Path

from citygate.core.contracts import Brief
from citygate.graph.model import NodeContext, NodeDescription, NodeKind, NodeRegistry, exec_in, exec_out, pin
from citygate.report.inputs import BriefArtifacts, BriefContext, read_previous_run
from citygate.report.page import render_brief

ARTIFACT_PINS: tuple[tuple[str, str], ...] = (
    ("plan", "SupplyPlan"),
    ("forecast", "Forecast"),
    ("scenarios", "ScenarioSet"),
    ("capacity", "Capacity"),
    ("adjustment", "DemandAdjustment"),
    ("terms", "SupplyTerms"),
    ("health", "AssetHealth"),
    ("findings", "InspectionFindings"),
    ("flood", "FloodImpact"),
    ("recommendations", "Recommendations"),
    ("variance", "VarianceReport"),
)


def brief_path(out_dir: Path, run_id: str) -> Path:
    """``brief-<run id>.html`` in ``out_dir``, with any character a file name cannot hold replaced."""
    return out_dir / f"brief-{re.sub(r'[^A-Za-z0-9._-]', '_', run_id)}.html"


def _run(ctx: NodeContext) -> None:
    # The exec wires order the run after the build. Reading the pin records the build in the brief's lineage.
    ctx.input("lakehouse")
    artifacts = BriefArtifacts(**{name: ctx.input(name) for name, _ in ARTIFACT_PINS})
    run = ctx.run
    context = BriefContext(
        run_id=run.run_id, graph_name=run.graph_name, as_of=artifacts.health.as_of, variables=dict(run.variables),
        previous_run=read_previous_run(run.warehouse, run.run_id, run.graph_name),
    )
    page, claims = render_brief(artifacts, context)
    path = brief_path(run.settings.out_dir, run.run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")
    ctx.set("brief", Brief(path=str(path), claims=claims))


def register(registry: NodeRegistry) -> None:
    registry.register(NodeDescription(
        id="report.brief", title="Write decision brief", category="Report",
        tooltip="Write the self-contained HTML decision brief, with every claim linked to its evidence.",
        kind=NodeKind.ACTION,
        inputs=(exec_in(), *(pin(name, kind) for name, kind in ARTIFACT_PINS), pin("lakehouse", "LakehouseBuild")),
        outputs=(exec_out(), pin("brief", "Brief")),
        run=_run,
    ))
