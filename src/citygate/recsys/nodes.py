"""Graph nodes for the recommender: recsys.recommend and recsys.uptake."""

from __future__ import annotations

import pandas as pd

from citygate.core.contracts import DemandAdjustment, Recommendations
from citygate.core.memo import cache_by_content
from citygate.core.plan import plan_year
from citygate.graph.model import NodeContext, NodeDescription, NodeKind, NodeRegistry, exec_in, exec_out, pin
from citygate.recsys import uptake
from citygate.recsys.pipeline import TWO_STAGE, run_recsys
from citygate.recsys.stats import sample_size_per_arm

_run_recsys = cache_by_content(run_recsys)


def _read(warehouse, table: str, required: tuple[str, ...]) -> pd.DataFrame:
    frame = warehouse.query(f'SELECT * FROM "{table}"')
    missing = [c for c in required if c not in frame.columns]
    if missing or frame.empty:
        raise ValueError(f"{table} must be non-empty with columns {list(required)}; missing {missing}")
    return frame


def _recommend(ctx: NodeContext) -> None:
    ctx.input("lakehouse")
    warehouse = ctx.run.warehouse
    customers = _read(warehouse, "dim_customer", ("customer_id", "segment", "town", "home_age_years",
                                                  "floor_area_sqft", "heating_system", "income_tier", "annual_therms"))
    offers = _read(warehouse, "dim_offer", ("offer_id", "category", "annual_therm_savings", "upfront_cost_usd",
                                            "rebate_usd"))
    events = _read(warehouse, "fct_interactions", ("customer_id", "offer_id", "event", "ts"))
    result = _run_recsys(customers, offers, events, seed=ctx.run.settings.seed)

    participation = result.lift.participation
    low, high = participation.difference_ci
    ctx.log(f"recsys.recommend in the last year {participation.rate_treatment:.1%} of offered and "
            f"{participation.rate_control:.1%} of holdout customers enrolled (difference {low:.1%} to {high:.1%}); "
            f"each click brought {result.lift.enrolments_per_click:.4f} extra enrolments")

    by_model = result.metrics.set_index("model")["ndcg_at_10"]
    ctx.log("recsys.recommend NDCG@10 " + ", ".join(f"{m}={v:.3f}" for m, v in by_model.items()))
    lift = by_model[TWO_STAGE] - by_model["popularity"]
    hit_rate = result.metrics.set_index("model").loc["popularity", "recall_at_10"]
    if lift > 0 and 0 < hit_rate < 1:
        users = sample_size_per_arm(hit_rate, lift, alpha=0.05, power=0.8)
        ctx.log(f"recsys.recommend an online test of this lift would need about {users} customers per arm")
    ctx.set("recommendations", Recommendations(frame=result.recommendations, metrics=result.metrics))


def _uptake(ctx: NodeContext) -> None:
    ctx.input("lakehouse")
    recommendations = ctx.input("recommendations")
    scale = float(ctx.input("uptake_scale"))
    warehouse = ctx.run.warehouse
    customers = _read(warehouse, "dim_customer", ("customer_id", "segment"))
    offers = _read(warehouse, "dim_offer", ("offer_id", "category", "annual_therm_savings"))
    months = plan_year(warehouse)
    weather = warehouse.query("SELECT date, hdd65 FROM fct_weather_daily")
    counts = warehouse.query("SELECT residential_customers FROM dim_customer_counts ORDER BY year DESC LIMIT 1")
    sample_residential = int((customers["segment"] == "residential").sum())
    population_scale = float(counts["residential_customers"].iloc[0]) / sample_residential

    by_category = uptake.expected_enrolments(recommendations.frame, customers, offers, scale)
    weights = uptake.hdd_weights(months, uptake.normal_year_hdd(weather))
    reduction, detail = uptake.demand_reduction(by_category, population_scale, months, weights)
    ctx.set("adjustment", DemandAdjustment(months=months, residential_reduction_mmcf=reduction, detail=detail))


def register(registry: NodeRegistry) -> None:
    registry.register(NodeDescription(
        id="recsys.recommend", title="Recommend offers", category="Recommender",
        tooltip="Two-stage recommender: top 10 efficiency offers per customer, with the enrolments each would cause.",
        kind=NodeKind.ACTION,
        inputs=(exec_in(), pin("lakehouse", "LakehouseBuild")),
        outputs=(exec_out(), pin("recommendations", "Recommendations")),
        run=_recommend,
    ))
    registry.register(NodeDescription(
        id="recsys.uptake", title="Program demand reduction", category="Recommender",
        tooltip="Residential gas demand the recommended programs remove, per plan month.",
        kind=NodeKind.ACTION,
        inputs=(exec_in(), pin("recommendations", "Recommendations"), pin("lakehouse", "LakehouseBuild"),
                pin("uptake_scale", "float", 1.0, "Multiplier on expected enrolments")),
        outputs=(exec_out(), pin("adjustment", "DemandAdjustment")),
        run=_uptake,
    ))
