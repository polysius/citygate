"""Graph node for storm-surge flooding."""

from __future__ import annotations

from datetime import date

import pandas as pd

from citygate.core.contracts import MONTHS_PER_PLAN, FloodImpact, SurgeFlood
from citygate.core.plan import plan_year
from citygate.graph.model import NodeDescription, NodeKind, NodeRegistry, exec_in, exec_out, pin
from citygate.hazard.storm import flood_depths, surge_state_probabilities


def _run_flood(ctx) -> None:
    ctx.input("lakehouse")
    warehouse = ctx.run.warehouse
    surge_m = float(ctx.input("surge_m"))
    month_index = int(ctx.input("storm_month_index"))
    if not 0 <= month_index < MONTHS_PER_PLAN:
        raise ValueError(f"storm_month_index must be 0 to {MONTHS_PER_PLAN - 1}, got {month_index}")
    assets = warehouse.query("SELECT asset_id, x_km, y_km, elevation_m FROM dim_asset")
    month = plan_year(warehouse)[month_index]
    ctx.set("flood", flood_impact(assets, month, surge_m, float(ctx.input("flood_risk_scale"))))


def flood_impact(assets: pd.DataFrame, month: date, surge_m: float, flood_risk_scale: float) -> FloodImpact:
    """The flooding of a storm in ``month``: certain with a ``surge_m`` above 0, else the weighted surges."""
    frame = flood_depths(assets, surge_m)
    if surge_m > 0.0:
        states = (SurgeFlood(surge_m, 1.0, frame),)
    else:
        probabilities = surge_state_probabilities(flood_risk_scale)
        states = tuple(
            SurgeFlood(surge, probability, flood_depths(assets, surge))
            for surge, probability in probabilities.items()
        )
    return FloodImpact(
        surge_m=surge_m,
        storm_month=month if surge_m > 0.0 else None,
        frame=frame,
        risk_month=month,
        surge_states=states,
    )


def register(registry: NodeRegistry) -> None:
    registry.register(NodeDescription(
        id="hazard.flood", title="Storm surge flood", category="Hazard",
        tooltip="Run storm surges over the territory and record the deepest water at each asset site.",
        kind=NodeKind.ACTION,
        inputs=(
            exec_in(), pin("lakehouse", "LakehouseBuild"),
            pin("surge_m", "float", 0.0, "Sea level rise at the western boundary at the storm's peak, in metres."),
            pin("storm_month_index", "int", 4, "Which month of the plan year the storm hits, 0 for the first."),
            pin("flood_risk_scale", "float", 1.0,
                "Multiplier on the chance of each surge state; 0 means no flood risk. "
                "Ignored when surge_m makes a storm certain."),
        ),
        outputs=(exec_out(), pin("flood", "FloodImpact")),
        run=_run_flood,
    ))
