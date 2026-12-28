"""A small warehouse for the console and API tests: two successful runs whose numbers differ.

``run-old`` started first; ``run-new`` is the latest and has twice the nominations, so a test that reads
the wrong run sees the wrong number. Every ``art_*`` table the front ends read carries both runs.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse

OLD, NEW = "run-old", "run-new"
MONTHS = [date(2027, 1, 1), date(2027, 2, 1), date(2027, 3, 1)]
FORECAST_DAYS = 4
LIBRARY_LABELS = ("clean", "crack")
LIBRARY_PHOTOS_PER_LABEL = 3
BRIEF_HTML = "<html><body><h1>Winter brief</h1></body></html>"


def build_small_settings(root: Path) -> Settings:
    """Write the warehouse, the defect library photos and a brief under ``root``; return its settings."""
    settings = Settings(data_dir=root)
    with Warehouse(settings.warehouse_path) as warehouse:
        _write_runs(warehouse)
        for run_id, scale in ((OLD, 1), (NEW, 2)):
            for table, frame in _run_tables(run_id, scale, settings).items():
                warehouse.append(table, frame)
        warehouse.replace("dim_defect_library", _write_library(settings))
    return settings


def add_failed_run(settings: Settings) -> None:
    """A run newer than both, with no results: the latest *successful* run must still be ``run-new``."""
    with Warehouse(settings.warehouse_path) as warehouse:
        warehouse.append("runs", pd.DataFrame([_run_row("run-failed", datetime(2027, 1, 1), "failed")]))


def _run_row(run_id: str, started: datetime, status: str = "ok") -> dict:
    return {
        "run_id": run_id,
        "graph": "decision_cycle",
        "variables_json": "{}",
        "started_at": started,
        "finished_at": started,
        "status": status,
    }


def _write_runs(warehouse: Warehouse) -> None:
    warehouse.append("runs", pd.DataFrame([_run_row(OLD, datetime(2026, 1, 1)), _run_row(NEW, datetime(2026, 2, 1))]))


def _newer_columns(run_id: str, **columns: list) -> dict[str, list]:
    """Columns only ``run-new`` writes, as if ``run-old`` predated them: the warehouse holds NULL for it."""
    return columns if run_id == NEW else {}


def _run_tables(run_id: str, scale: int, settings: Settings) -> dict[str, pd.DataFrame]:
    ids = {name: f"{run_id}-{name}" for name in ("lake", "forecast", "plan", "brief")}
    keys = {"run_id": run_id}
    brief_path = settings.out_dir / f"brief-{run_id}.html"
    brief_path.parent.mkdir(parents=True, exist_ok=True)
    if run_id == NEW:
        brief_path.write_text(BRIEF_HTML, encoding="utf-8")

    forecast_days = [date(2027, 1, 1 + step) for step in range(FORECAST_DAYS)]
    tables = {
        "artifacts": pd.DataFrame(
            {
                "run_id": run_id,
                "artifact_id": list(ids.values()),
                "kind": ["LakehouseBuild", "Forecast", "SupplyPlan", "Brief"],
                "node_id": [1, 2, 3, 4],
                "node_type": ["lakehouse.build", "forecast.train", "decision.plan", "report.brief"],
            }
        ),
        "lineage": pd.DataFrame(
            {
                "run_id": run_id,
                "artifact_id": [ids["forecast"], ids["plan"], ids["plan"], ids["brief"]],
                "consumed_artifact_id": [ids["lake"], ids["forecast"], ids["lake"], ids["plan"]],
            }
        ),
        "art_supply_plan": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["plan"],
                "month": MONTHS,
                "nomination_mmcf": [100.0 * scale, 300.0 * scale, 200.0 * scale],
                "peaking_active": [False, True, False],
                "mean_demand_mmcf": [90.0, 280.0, 190.0],
                "pipeline_cap_mmcf": [250.0, 250.0, 250.0],
                "peaking_cap_mmcf": [50.0, 50.0, 50.0],
                "storage_cap_mmcf": [500.0, 500.0, 500.0],
                "citygate_price": [5.0, 9.0, 6.0],
                "expected_storage_withdrawn_mmcf": [0.0, 30.0, 10.0],
                "expected_storage_injected_mmcf": [20.0, 0.0, 0.0],
                "expected_peaking_mmcf": [0.0, 15.0, 0.0],
                "expected_unserved_mmcf": [0.0, 2.0, 0.0],
            }
        ),
        "art_maintenance_schedule": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["plan"],
                "asset_id": ["CS-B"],
                "earliest_month": [MONTHS[0]],
                "latest_month": [MONTHS[2]],
                "rule_month": [MONTHS[2]],
                "chosen_month": [MONTHS[scale - 1]],  # the two runs choose different months
                "share": [0.2],
                "rule_start_date": [MONTHS[2] + pd.Timedelta(days=20)],
                "kept_usual_date": [None if scale == 1 else False],  # the older run predates the column
            }
        ),
        "art_plan_strategies": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["plan"],
                "strategy": ["optimised", "rule_of_thumb"],
                "expected_cost_musd": [10.0 * scale, 12.0 * scale],
                "served_fraction": [1.0, 0.98],
                "expected_cost_without_flood_risk_musd": [10.0 * scale - 0.25 * scale, 11.0 * scale],
                "flood_risk_premium_musd": [0.25 * scale, 1.0 * scale],
                # The optimised plan's worst case sits at the capacity ceiling; the rule of thumb's is below it.
                **_newer_columns(
                    run_id,
                    lowest_served_fraction=[0.97, 0.95],
                    reference_expected_cost_musd=[21.0, 25.0],
                    reference_lowest_served_fraction=[0.96, 0.94],
                ),
            }
        ),
        # Two states, two months each: the worst month of the 3 m surge is February.
        "art_capacity_surge_states": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["plan"],
                "surge_m": [0.0, 0.0, 3.0, 3.0],
                "probability": [0.9, 0.9, 0.1, 0.1],
                "month": [MONTHS[0], MONTHS[1], MONTHS[0], MONTHS[1]],
                "pipeline_lost": 0.0,
                "peaking_lost": [0.0, 0.0, 0.3, 0.6],
                "storage_lost": 0.0,
            }
        ),
        "art_plan_surge_outcomes": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["plan"],
                "scenario": [0, 1, 0, 1],
                "weather_year": [2015, 2016, 2015, 2016],
                "surge_m": [0.0, 0.0, 3.0, 3.0],
                "probability": [0.9, 0.9, 0.1, 0.1],
                "total_cost_musd": [8.0 * scale, 10.0 * scale, 14.0 * scale, 16.0 * scale],
                "unserved_mmcf": [0.0, 0.0, 4.0, 6.0],
                "served_fraction": [1.0, 1.0, 0.97, 0.99],
                "peaking_mmcf": [1.0, 2.0, 0.5, 0.5],
                **_newer_columns(
                    run_id,
                    capacity_bound_served_fraction=[1.0, 1.0, 0.97, 0.99],
                    capacity_bound_unserved_mmcf=[0.0, 0.0, 6.0, 2.0],
                    capacity_bound_limits=["", "", "pipeline, peaking", "pipeline"],
                ),
            }
        ),
        "art_capacity": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["plan"],
                "month": MONTHS,
                "pipeline": [1.0, 0.8, 1.0],
                "peaking": [1.0, 1.0, 1.0],
                "storage": [1.0, 1.0, 1.0],
            }
        ),
        "art_capacity_derates": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["plan"],
                "asset_id": ["CS-A", "CS-A", "CS-B"],
                "resource": "pipeline",
                "month": [MONTHS[0], MONTHS[1], MONTHS[1]],
                "lost_fraction": [0.1, 0.2, 0.5],
                "reason": ["anomaly_alert", "overhaul", "overhaul"],
            }
        ),
        "art_demand_adjustment": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["plan"],
                "month": MONTHS,
                "offer_category": "weatherization",
                "expected_enrollments": 5.0,
                "reduction_mmcf": [1.0 * scale, 2.0 * scale, 3.0 * scale],
            }
        ),
        "art_forecast_points": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["forecast"],
                "target_date": forecast_days,
                "step": range(1, FORECAST_DAYS + 1),
                "point": [200.0, 210.0, 230.0, 220.0],
                "lower_80": [180.0, 190.0, 205.0, 200.0],
                "upper_80": [220.0, 230.0, 255.0, 240.0],
                "lower_95": [170.0, 180.0, None, 190.0],
                "upper_95": [230.0, 240.0, 265.0, 250.0],
                "series_id": "sendout",
                "model": "gbm",
            }
        ),
        "art_forecast_backtest": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["forecast"],
                "model": ["gbm", "seasonal_naive"],
                "horizon_days": [7, 7],
                "mase": [0.3, 1.0],
                "coverage_80": [0.75, None],
                "folds": [6, 6],
                "series_id": "sendout",
                "drift_psi": 0.1,
                **_newer_columns(run_id, month_ahead_mape=[0.05, 0.12], month_ahead_bias=[0.02, -0.04]),
            }
        ),
        "art_asset_health": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["plan"],
                "asset_id": ["CS-A", "CS-B"],
                "predicted_rul_cycles": [40.0, 120.0],
                "anomaly_score": [0.9, 0.1],
                "is_alert": [True, False],
                "as_of": date(2027, 1, 1),
            }
        ),
        "art_inspection_findings": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["plan"],
                "image_id": ["p1", "p2", "p3"],
                "asset_id": ["CS-A", "CS-A", "CS-B"],
                "predicted_class": ["crack", "crack", "clean"],
                "confidence": [0.8, 0.6, 1.0],
            }
        ),
        "art_flood_impact": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["plan"],
                "asset_id": ["CS-A", "CS-B"],
                "max_depth_m": [1.5, 0.0],
                "surge_m": 2.5,
            }
        ),
        "art_recommendations": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["plan"],
                "customer_id": ["c-1", "c-1", "c-2"],
                "offer_id": ["o-1", "o-2", "o-1"],
                "rank": [1, 2, 1],
                "score": [0.9 * scale, 0.5, 0.7],
                "enroll_probability": [0.4, 0.2, 0.3],
            }
        ),
        "art_brief_claims": pd.DataFrame(
            {
                **keys,
                "artifact_id": ids["brief"],
                "claim_id": ["k1"],
                "text": "claim",
                "verdict": "supported",
                "source_kind": "sql",
                "source_ref": "x",
                "path": str(brief_path),
            }
        ),
    }
    if run_id == NEW:  # run-old predates these three tables
        tables["art_site_protection"] = _site_protection(keys | {"artifact_id": ids["plan"]})
        tables["art_weather_information"] = _weather_information(keys | {"artifact_id": ids["plan"]})
        tables["art_service_target"] = _service_target(keys | {"artifact_id": ids["plan"]})
        tables["art_break_even"] = _break_even(keys | {"artifact_id": ids["plan"]})
    return tables


def _break_even(keys: dict[str, str]) -> pd.DataFrame:
    """Stored out of order: demand needs the least move, and no storage move was found."""
    return pd.DataFrame(
        {
            **keys,
            "input": ["Storage capacity", "Pipeline capacity", "Demand level"],
            "source": ["synthetic", "synthetic", "real"],
            "direction": ["up", "up", "down"],
            "ceiling_move": [None, 0.003, 0.002],
            "plan_move": [None, 0.003, 0.002],
            "cost_musd": [None, 20.3, 19.5],
            "added_cost_musd": [None, 0.3, -0.5],
            "relative_gap": [None, 0.0, 0.0],
            "status": ["beyond 50%", "found", "found"],
        }
    )


def _site_protection(keys: dict[str, str]) -> pd.DataFrame:
    """Two flooded sites and all at once, stored out of order. LNG-A narrowly misses the target."""
    return pd.DataFrame(
        {
            **keys,
            "asset_id": ["every site", "LNG-B", "LNG-A"],
            "resource": [None, "peaking", "peaking"],
            "protected_cost_musd": [19.0, 19.9, 19.6],
            "value_musd": [1.0, 0.1, 0.4],
            "lowest_served_fraction": [0.99, 0.979996, 0.9882],
        }
    )


def _service_target(keys: dict[str, str]) -> pd.DataFrame:
    """Capacity rules the target out with nothing protected; protecting LNG-A meets it. Stored out of order."""
    return pd.DataFrame(
        {
            **keys,
            "asset_id": ["every site", "LNG-B", "LNG-A", "no site"],
            "status": ["met", "ceiling_short", "met", "ceiling_short"],
            "ceiling_served_fraction": [0.99, 0.979996, 0.9882, 0.97],
            "expected_cost_musd": [19.0, None, 19.6, None],
            "added_cost_musd": [-1.0, None, -0.4, None],
            "protection_value_musd": [None, None, None, None],
            "lowest_served_fraction": [0.99, None, 0.9882, None],
            "nominated_mmcf": [1200.0, None, 1250.0, None],
            "peaking_months": ["", None, "2027-02", None],
            "overhaul_months": ["CS-B 2027-02", None, "CS-B 2027-02", None],
        }
    )


def _weather_information(keys: dict[str, str]) -> pd.DataFrame:
    """The three plans, stored out of order. The plan for an average winter contracts no peaking."""
    return pd.DataFrame(
        {
            **keys,
            "plan": ["perfect_weather_foresight", "mean_weather", "optimised"],
            "expected_cost_musd": [19.0, 21.5, 20.0],
            "lowest_served_fraction": [None, 0.95, 0.97],
            "nominated_mmcf": [None, 1100.0, 1200.0],
            "peaking_months": [None, "", "2027-02"],
            "overhaul_months": [None, "CS-B 2027-03", "CS-B 2027-02"],
        }
    )


def add_plan_changes(settings: Settings) -> None:
    """Give ``run-new`` a peaking month ``run-old`` lacks, and both runs the outcomes their costs come from.

    The two runs already differ in every nomination and in the month of the one overhaul.
    """
    outcomes = pd.DataFrame(
        {
            "run_id": [OLD, OLD, NEW, NEW],
            "strategy": "optimised",
            "weather_year": [2015, 2016, 2015, 2016],
            "total_cost_musd": [9.0, 11.0, 19.0, 21.0],
        }
    )
    with Warehouse(settings.warehouse_path) as warehouse:
        warehouse.append("art_plan_strategy_outcomes", outcomes)
        warehouse.execute("UPDATE art_supply_plan SET peaking_active = true WHERE run_id = ? AND month = ?",
                          [NEW, MONTHS[2]])


def move_to_another_graph(settings: Settings, run_id: str) -> None:
    with Warehouse(settings.warehouse_path) as warehouse:
        warehouse.execute("UPDATE runs SET graph = 'another_graph' WHERE run_id = ?", [run_id])


def add_trended_scenarios(settings: Settings, run_id: str, trend_f_per_year: float) -> None:
    """Store the run's scenarios as moved along a warming trend, and the variable that asked for it."""
    scenarios = pd.DataFrame({"run_id": [run_id], "scenario": [0], "trend_f_per_year": [trend_f_per_year]})
    with Warehouse(settings.warehouse_path) as warehouse:
        warehouse.append("art_demand_scenarios", scenarios)
    set_weather_trend(settings, run_id)


def set_weather_year_count(settings: Settings, run_id: str, count: int) -> None:
    """Record the run as fitted to another window, as ``--set weather_year_count`` stores it."""
    _set_variables(settings, run_id, {"weather_year_count": str(count)})


def set_weather_trend(settings: Settings, run_id: str) -> None:
    """Record the run as fitted to trended weather years, as ``--set trend_weather_years=True`` stores it."""
    _set_variables(settings, run_id, {"trend_weather_years": "True"})


def _set_variables(settings: Settings, run_id: str, variables: dict[str, str]) -> None:
    with Warehouse(settings.warehouse_path) as warehouse:
        warehouse.execute("UPDATE runs SET variables_json = ? WHERE run_id = ?", [json.dumps(variables), run_id])


def _write_library(settings: Settings) -> pd.DataFrame:
    """Photos a handcrafted embedder can tell apart: plain grey, and grey with a dark diagonal crack."""
    rows = []
    folder = settings.data_dir / "synthetic" / "vision" / "images"
    folder.mkdir(parents=True, exist_ok=True)
    for label in LIBRARY_LABELS:
        for number in range(LIBRARY_PHOTOS_PER_LABEL):
            image = Image.new("RGB", (96, 96), (128 + number, 128, 128))
            if label == "crack":
                ImageDraw.Draw(image).line([(0, 10 + number), (95, 80 - number)], fill=(10, 10, 10), width=3)
            image_id = f"lib-{label}-{number}"
            image.save(folder / f"{image_id}.png")
            rows.append(
                {
                    "image_id": image_id,
                    "label": label,
                    "path": f"synthetic/vision/images/{image_id}.png",
                    "source": "synthetic",
                }
            )
    return pd.DataFrame(rows)
