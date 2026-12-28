"""Small artifacts built straight from the contracts, so the report tests need no other module."""

from __future__ import annotations

import dataclasses
from datetime import date

import numpy as np
import pandas as pd

from citygate.core.contracts import (
    AssetHealth,
    Capacity,
    Citation,
    DemandAdjustment,
    FloodImpact,
    Forecast,
    InspectionFindings,
    Recommendations,
    ScenarioSet,
    SupplyPlan,
    SupplyTerms,
    SurgeCapacity,
    VarianceReport,
    plan_months,
)
from citygate.report import BriefArtifacts
from citygate.world.fleet import FILED_SUPPLY_TERMS

MONTHS = plan_months(date(2026, 11, 1))
WEATHER_YEARS = (2019, 2020, 2021)


def make_schedule() -> pd.DataFrame:
    """One overhaul brought forward from its usual month and one kept on its usual date."""
    nov, mar, jun = MONTHS[0], MONTHS[4], MONTHS[7]
    return pd.DataFrame(
        [
            ("CS-A-2", nov, mar, mar, nov, 0.2, date(2027, 3, 6), False, nov, False),
            ("CS-C-1", nov, jun, jun, jun, 0.1, date(2027, 6, 4), True, jun, True),
        ],
        columns=list(SupplyPlan.MAINTENANCE_COLUMNS),
    )


def make_strategy_outcomes(strategies: pd.DataFrame) -> pd.DataFrame:
    """Three weather years per strategy whose means are the strategy's summary row."""
    return pd.DataFrame([
        {
            "strategy": row.strategy,
            "weather_year": year,
            "total_cost_musd": row.expected_cost_musd + cost_swing,
            "unserved_mmcf": unserved,
            "served_fraction": row.served_fraction + served_swing,
        }
        for row in strategies.itertuples()
        for year, cost_swing, served_swing, unserved in zip(
            WEATHER_YEARS, (-8.0, 0.0, 8.0), (0.009, 0.009, -0.018), (0.0, 0.0, 12.0), strict=True
        )
    ])


# What a 3 m surge takes off the served fraction of the coldest weather year.
SURGE_SERVICE_LOSS = 0.01
BOUND_HEADROOM = 0.005
CASE_DEMAND_MMCF = 20_000.0


def make_surge_outcomes(outcomes: pd.DataFrame) -> pd.DataFrame:
    """No surge nine times in ten; a 3 m surge costs a little more and serves less in the coldest year."""
    calm = outcomes.assign(surge_m=0.0, probability=0.9)
    flooded = outcomes.assign(surge_m=3.0, probability=0.1, total_cost_musd=outcomes["total_cost_musd"] + 1.0)
    flooded.loc[2, "served_fraction"] -= SURGE_SERVICE_LOSS
    cases = pd.concat([calm, flooded], ignore_index=True)
    # By default more capacity than the plan contracts for could serve a little more of every short case.
    bound = (cases["served_fraction"] + BOUND_HEADROOM).clip(upper=1.0)
    return cases.assign(
        capacity_bound_served_fraction=bound,
        capacity_bound_unserved_mmcf=(1.0 - bound) * CASE_DEMAND_MMCF,
        capacity_bound_limits=np.where(bound < 1.0, "pipeline, peaking", ""),
    )


def make_maintenance_jobs() -> pd.DataFrame:
    """The windows behind ``make_schedule``. Plan days 125 and 215 fall in March and June."""
    return pd.DataFrame(
        [("CS-A-2", "pipeline", 0.2, 20, 0, 4, 125), ("CS-C-1", "pipeline", 0.1, 15, 0, 7, 215)],
        columns=list(Capacity.MAINTENANCE_COLUMNS),
    )


def make_plan(
    optimised_cost: float = 118.5, rule_cost: float = 126.0, served: float = 0.991, *, held_out: bool = True,
    movable: bool = True, fixed_maintenance_extra: float = 3.0, held_out_maintenance_extra: float = 1.25,
) -> SupplyPlan:
    """With ``held_out``, the optimised plan does worse on weather it was not fitted to, the rule a little better."""
    by_month = pd.DataFrame({
        "month": list(MONTHS),
        "nomination_mmcf": np.linspace(2000.0, 3000.0, 12),
        "peaking_active": [False, False, True, True, True, False] + [False] * 6,
        "mean_demand_mmcf": np.linspace(2100.0, 3100.0, 12),
        "pipeline_cap_mmcf": np.full(12, 3200.0),
        "peaking_cap_mmcf": np.full(12, 270.0),
        "storage_cap_mmcf": np.full(12, 2000.0),
        "citygate_price": np.linspace(4.0, 6.0, 12),
        "nomination_without_flood_mmcf": np.linspace(2000.0, 3000.0, 12),
        "peaking_active_without_flood": [False, False, True, True, True, False] + [False] * 6,
        # The twelve months add up to the means of the yearly columns below.
        "expected_storage_withdrawn_mmcf": np.full(12, 1000.0 / 12),
        "expected_storage_injected_mmcf": np.full(12, 40.0),
        "expected_peaking_mmcf": np.full(12, 170.0 / 12),
        "expected_unserved_mmcf": np.full(12, 4.0 / 12),
    })
    outcomes = pd.DataFrame({
        "scenario": [0, 1, 2],
        "weather_year": list(WEATHER_YEARS),
        "total_cost_musd": [optimised_cost - 8, optimised_cost, optimised_cost + 8],
        "unserved_mmcf": [0.0, 0.0, 12.0],
        "served_fraction": [served + 0.009, served + 0.009, served - 0.018],
        "peaking_mmcf": [100.0, 150.0, 260.0],
        "storage_withdrawn_mmcf": [900.0, 1000.0, 1100.0],
        "surplus_resold_mmcf": [40.0, 10.0, 0.0],
    })
    strategies = pd.DataFrame({
        "strategy": ["optimised", "rule_of_thumb"],
        "expected_cost_musd": [optimised_cost, rule_cost],
        "served_fraction": [served, 0.962],
    })
    if held_out:
        strategies = pd.concat([strategies, pd.DataFrame({
            "strategy": ["optimised_out_of_sample", "rule_of_thumb_out_of_sample"],
            "expected_cost_musd": [optimised_cost + 2.0, rule_cost - 0.5],
            "served_fraction": [served - 0.006, 0.955],
        })], ignore_index=True)
    if movable:
        fixed = [("optimised_fixed_maintenance", optimised_cost + fixed_maintenance_extra, served)]
        if held_out:
            fixed.append((
                "optimised_fixed_maintenance_out_of_sample",
                optimised_cost + 2.0 + held_out_maintenance_extra, served - 0.006,
            ))
        strategies = pd.concat(
            [strategies, pd.DataFrame(fixed, columns=list(SupplyPlan.STRATEGY_COLUMNS))], ignore_index=True,
        )
    strategies["expected_cost_without_flood_risk_musd"] = strategies["expected_cost_musd"] - 0.4
    strategies["flood_risk_premium_musd"] = 0.4
    # The worst single case is the coldest weather year under the 3 m surge; held-out rows keep none.
    in_sample = ~strategies["strategy"].str.endswith("_out_of_sample")
    strategies["lowest_served_fraction"] = (strategies["served_fraction"] - 0.018 - SURGE_SERVICE_LOSS).where(in_sample)
    return SupplyPlan(
        months=MONTHS, by_month=by_month, outcomes=outcomes, strategies=strategies,
        strategy_outcomes=make_strategy_outcomes(strategies), surge_outcomes=make_surge_outcomes(outcomes),
        expected_cost_musd=optimised_cost, served_fraction=served,
        site_protection=make_site_protection(optimised_cost),
        weather_information=make_weather_information(optimised_cost),
        service_target=make_service_target(optimised_cost),
        **({"maintenance": make_schedule()} if movable else {}),
    )


def make_weather_information(optimised_cost: float) -> pd.DataFrame:
    """The plan for an average winter costs more and serves less; knowing the year in advance saves a little."""
    rows = [
        ("optimised", optimised_cost, 0.963, 30_000.0, "2027-01, 2027-02, 2027-03", "", 0.0),
        ("mean_weather", optimised_cost + 4.25, 0.901, 29_500.0, "2027-01", "", 0.0),
        ("perfect_weather_foresight", optimised_cost - 1.5, None, None, None, None, None),
    ]
    return pd.DataFrame(rows, columns=list(SupplyPlan.WEATHER_INFORMATION_COLUMNS))


def make_break_even() -> pd.DataFrame:
    """The smallest synthetic move is in the pipeline; peaking needs more, and no storage move was found."""
    rows = [
        ("Pipeline capacity", "synthetic", "up", 0.003, 0.003, 101.0, 1.0, 0.0, "found"),
        ("Storage capacity", "synthetic", "up", None, None, None, None, None, "beyond 50%"),
        ("Peaking capacity", "synthetic", "up", 0.065, 0.065, 99.0, -1.0, 0.0, "found"),
        ("Demand level", "real", "down", 0.002, 0.002, 96.0, -4.0, 0.0, "found"),
    ]
    table = pd.DataFrame(rows, columns=list(SupplyPlan.BREAK_EVEN_COLUMNS))
    numbers = ["ceiling_move", "plan_move", "cost_musd", "added_cost_musd", "relative_gap"]
    return table.astype({column: float for column in numbers})


def make_service_target(optimised_cost: float, *, unprotected_met: bool = True) -> pd.DataFrame:
    """Meeting the target costs $1.20M more than the optimised plan, and $0.20M more with LNG-A protected."""
    rows = [
        ("no site", "met" if unprotected_met else "ceiling_short", 0.99, 1.2, None),
        ("LNG-A", "met", 0.99, 0.2, 1.0),
        ("every site", "met", 0.99, 0.1, 1.1),
    ]
    table = pd.DataFrame([
        {
            "asset_id": asset, "status": status, "ceiling_served_fraction": ceiling,
            "expected_cost_musd": optimised_cost + added, "added_cost_musd": added,
            "protection_value_musd": worth, "lowest_served_fraction": 0.98, "nominated_mmcf": 30_000.0,
            "peaking_months": "2027-01", "overhaul_months": "",
        }
        for asset, status, ceiling, added, worth in rows
    ], columns=list(SupplyPlan.SERVICE_TARGET_COLUMNS))
    if not unprotected_met:
        table.loc[0, ["expected_cost_musd", "added_cost_musd", "lowest_served_fraction", "nominated_mmcf"]] = None
        table["protection_value_musd"] = None
    return table.astype({"protection_value_musd": float})


def make_site_protection(optimised_cost: float) -> pd.DataFrame:
    """Protecting the LNG plant is worth more than the other flooded site and still misses the target."""
    rows = [("CS-A-1", "pipeline", 0.05, 0.961), ("LNG-A", "peaking", 0.3, 0.975), ("every site", None, 0.4, 0.975)]
    return pd.DataFrame(
        [(asset, resource, optimised_cost - value, value, lowest) for asset, resource, value, lowest in rows],
        columns=list(SupplyPlan.PROTECTION_COLUMNS),
    )


def make_forecast() -> Forecast:
    backtest = pd.DataFrame({
        "model": ["gbm", "gbm", "seasonal_naive", "seasonal_naive"],
        "horizon_days": [7, 30, 7, 30],
        "mase": [0.62, 0.81, 1.0, 1.0],
        "coverage_80": [0.79, 0.83, 0.74, 0.77],
        "folds": [5, 5, 5, 5],
        "mase_known_weather": [0.44, 0.55, 1.0, 1.0],
        "month_ahead_mape": [0.063, 0.063, 0.118, 0.118],
        "month_ahead_bias": [0.041, 0.041, -0.027, -0.027],
    })
    points = pd.DataFrame({
        "target_date": [date(2026, 11, 1)], "step": [1], "point": [10.0], "lower_80": [8.0], "upper_80": [12.0],
        "lower_95": [7.0], "upper_95": [13.0],
    })
    return Forecast(series_id="total", champion="gbm", points=points, backtest=backtest, drift_psi=0.07)


def make_scenarios() -> ScenarioSet:
    base = np.linspace(1500.0, 2500.0, 12)
    residential = np.vstack([base * scale for scale in (0.9, 1.0, 1.15)])
    return ScenarioSet(
        months=MONTHS, weather_years=WEATHER_YEARS, residential_mmcf=residential, commercial_mmcf=residential * 0.4,
    )


def make_capacity(*, crack_on: str | None = None) -> Capacity:
    rows = [
        {"asset_id": "CS-A-1", "resource": "pipeline", "month": m, "lost_fraction": 0.05,
         "reason": "scheduled overhaul"}
        for m in MONTHS[:2]
    ]
    if crack_on:
        rows += [
            {"asset_id": crack_on, "resource": "pipeline", "month": m, "lost_fraction": 0.2, "reason": "crack repair"}
            for m in MONTHS[2:5]
        ]
    dry = Capacity(
        months=MONTHS, pipeline=np.full(12, 0.9), peaking=np.ones(12), storage=np.ones(12), detail=pd.DataFrame(rows),
        maintenance=make_maintenance_jobs(),
    )
    flooded_peaking = np.ones(12)
    flooded_peaking[2] = 0.6
    surge_states = (
        SurgeCapacity(0.0, 0.9, dry),
        SurgeCapacity(3.0, 0.1, dataclasses.replace(dry, peaking=flooded_peaking)),
    )
    return dataclasses.replace(dry, surge_states=surge_states, risk_month=MONTHS[2], without_flood=dry)


def make_adjustment() -> DemandAdjustment:
    reduction = np.linspace(5.0, 20.0, 12)
    detail = pd.DataFrame({
        "month": list(MONTHS),
        "offer_category": ["thermostat"] * 12,
        "expected_enrollments": np.full(12, 100.0),
        "reduction_mmcf": reduction,
    })
    return DemandAdjustment(months=MONTHS, residential_reduction_mmcf=reduction, detail=detail)


def make_terms() -> SupplyTerms:
    citations = {
        name: Citation(doc_id="gas-supply-plan", page=index + 3, section="Resources")
        for index, name in enumerate(SupplyTerms.TERM_NAMES) if name != "surplus_resale_fraction"
    }
    return SupplyTerms(values=dict(FILED_SUPPLY_TERMS), citations=citations)


def make_health(*, alert_on: str = "CS-B-2") -> AssetHealth:
    frame = pd.DataFrame({
        "asset_id": ["CS-A-1", alert_on],
        "predicted_rul_cycles": [210.0, 35.0],
        "anomaly_score": [0.1, 0.9],
        "is_alert": [False, True],
    })
    metrics = pd.DataFrame({"model": ["gbm"], "rmse": [18.0], "nasa_score": [900.0]})
    return AssetHealth(as_of=date(2026, 10, 15), frame=frame, metrics=metrics)


def make_findings(*, crack_on: str = "CS-B-2") -> InspectionFindings:
    frame = pd.DataFrame({
        "image_id": ["i1", "i2", "i3"],
        "asset_id": [crack_on, crack_on, "CS-A-1"],
        "predicted_class": ["crack", "crack", "clean"],
        "confidence": [0.9, 0.8, 0.95],
    })
    metrics = pd.DataFrame({
        "embedder": ["handcrafted", "raw_pixels", "colour_histogram"],
        "recall_at_1": [0.77, 0.41, 0.6], "mean_ap": [0.7, 0.35, 0.55],
    })
    return InspectionFindings(frame=frame, metrics=metrics)


def make_flood() -> FloodImpact:
    frame = pd.DataFrame({"asset_id": ["CS-A-1", "LNG-1"], "max_depth_m": [0.0, 1.4]})
    return FloodImpact(surge_m=2.0, storm_month=date(2027, 1, 1), frame=frame)


def make_recommendations() -> Recommendations:
    frame = pd.DataFrame({
        "customer_id": ["c1"], "offer_id": ["o1"], "rank": [1], "score": [0.8], "enroll_probability": [0.3],
    })
    metrics = pd.DataFrame({
        "model": ["popularity", "two_tower"],
        "recall_at_10": [0.21, 0.34], "ndcg_at_10": [0.12, 0.2], "mrr": [0.1, 0.17], "coverage": [0.05, 0.4],
    })
    return Recommendations(frame=frame, metrics=metrics)


def make_variance() -> VarianceReport:
    return VarianceReport(frame=pd.DataFrame({
        "month": list(MONTHS[:3]),
        "weather_effect_musd": [-1.5, -2.0, 0.5],
        "volume_effect_musd": [0.4, 0.3, 0.2],
        "mix_effect_musd": [0.1, -0.1, 0.0],
        "price_effect_musd": [0.8, 0.9, 1.1],
        "total_variance_musd": [-0.2, -0.9, 1.8],
    }))


def make_artifacts(**overrides) -> BriefArtifacts:
    parts = {
        "plan": make_plan(), "forecast": make_forecast(), "scenarios": make_scenarios(),
        "capacity": make_capacity(), "adjustment": make_adjustment(), "terms": make_terms(),
        "health": make_health(), "findings": make_findings(), "flood": make_flood(),
        "recommendations": make_recommendations(), "variance": make_variance(),
    }
    return BriefArtifacts(**{**parts, **overrides})
