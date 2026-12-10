"""Graph node for storm-surge flooding."""

from __future__ import annotations

from citygate.core.contracts import MONTHS_PER_PLAN, FloodImpact
from citygate.core.plan import plan_year
from citygate.graph.model import NodeDescription, NodeKind, NodeRegistry, exec_in, exec_out, pin
from citygate.hazard.storm import flood_depths


def _run_flood(ctx) -> None:
    ctx.input("lakehouse")
    warehouse = ctx.run.warehouse
    surge_m = float(ctx.input("surge_m"))
    month_index = int(ctx.input("storm_month_index"))
    if not 0 <= month_index < MONTHS_PER_PLAN:
        raise ValueError(f"storm_month_index must be 0 to {MONTHS_PER_PLAN - 1}, got {month_index}")
    assets = warehouse.query("SELECT asset_id, x_km, y_km, elevation_m FROM dim_asset")
    ctx.set("flood", FloodImpact(
        surge_m=surge_m,
        storm_month=plan_year(warehouse)[month_index] if surge_m > 0.0 else None,
        frame=flood_depths(assets, surge_m),
    ))


def register(registry: NodeRegistry) -> None:
    registry.register(NodeDescription(
        id="hazard.flood", title="Storm surge flood", category="Hazard",
        tooltip="Run a storm surge over the territory and record the deepest water at each asset site.",
        kind=NodeKind.ACTION,
        inputs=(
            exec_in(), pin("lakehouse", "LakehouseBuild"),
            pin("surge_m", "float", 0.0, "Sea level rise at the western boundary at the storm's peak, in metres."),
            pin("storm_month_index", "int", 4, "Which month of the plan year the storm hits, 0 for the first."),
        ),
        outputs=(exec_out(), pin("flood", "FloodImpact")),
        run=_run_flood,
    ))
