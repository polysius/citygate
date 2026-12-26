"""Graph nodes for turbine health and the capacity model."""

from __future__ import annotations

from citygate.assets.capacity import build_capacity
from citygate.assets.health import assess_health
from citygate.core.contracts import AssetHealth
from citygate.core.plan import as_of, plan_year
from citygate.graph.model import NodeDescription, NodeKind, NodeRegistry, exec_in, exec_out, pin


def _run_health(ctx) -> None:
    ctx.input("lakehouse")  # records lineage and fails if the build has not run; exec wires order the run
    warehouse = ctx.run.warehouse
    readings = warehouse.query("SELECT * FROM fct_sensor_readings")
    history = readings[readings["fleet"] == "history"]
    current = readings[readings["fleet"] == "current"]
    if history.empty or current.empty:
        raise ValueError("fct_sensor_readings needs both a 'history' and a 'current' fleet")
    frame, metrics = assess_health(history, current, seed=ctx.run.settings.seed)
    ctx.set("health", AssetHealth(as_of=as_of(warehouse), frame=frame, metrics=metrics))


def _run_capacity(ctx) -> None:
    ctx.input("lakehouse")
    warehouse = ctx.run.warehouse
    assets = warehouse.query("SELECT asset_id, resource, capacity_share FROM dim_asset")
    ctx.set("capacity", build_capacity(
        assets, plan_year(warehouse), ctx.input("health"), ctx.input("findings"), ctx.input("flood"),
    ))


def register(registry: NodeRegistry) -> None:
    registry.register(NodeDescription(
        id="assets.health", title="Turbine health", category="Assets",
        tooltip="Predict each compressor unit's remaining life and score its sensors for anomalies.",
        kind=NodeKind.ACTION,
        inputs=(exec_in(), pin("lakehouse", "LakehouseBuild")),
        outputs=(exec_out(), pin("health", "AssetHealth")),
        run=_run_health,
    ))
    registry.register(NodeDescription(
        id="assets.capacity", title="Asset capacity", category="Assets",
        tooltip="Turn turbine health, inspections and flooding into monthly availability and overhaul windows.",
        kind=NodeKind.ACTION,
        inputs=(
            exec_in(), pin("health", "AssetHealth"), pin("findings", "InspectionFindings"),
            pin("flood", "FloodImpact"), pin("lakehouse", "LakehouseBuild"),
        ),
        outputs=(exec_out(), pin("capacity", "Capacity")),
        run=_run_capacity,
    ))
