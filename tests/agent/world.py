"""A small warehouse for the agent tests: real gold tables plus hand-sized recsys and artifact tables.

``real_gold`` (from tests/conftest.py) holds the real-data gold tables. The recsys gold tables and the
artifact tables of two runs are built here, small enough to read, so each benchmark answer is checkable
by eye. The older run has different values from the newer one, so a question that forgets to filter to
the latest run gets the wrong answer.
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd

from citygate.core.contracts import plan_months
from citygate.core.warehouse import Warehouse

OLD_RUN = "run-old"
NEW_RUN = "run-new"
MONTHS = plan_months(date(2026, 11, 1))
# (month_ahead_mape, month_ahead_bias) of each forecast model; a positive bias over-forecasts.
MONTH_AHEAD_SCORES = {"seasonal_naive": (0.09, -0.01), "hdd_linear": (0.06, 0.01), "gbm": (0.05, -0.02)}


def build_world(warehouse: Warehouse) -> None:
    """Add the recsys gold tables, a table the agent must not see, and two runs of artifact tables."""
    _recsys_gold(warehouse)
    warehouse.replace("silver_secret", pd.DataFrame({"password": ["hunter2"]}))
    truth = pd.DataFrame({"unit_id": [1], "true_rul_cycles": [99], "source": ["synthetic"]})
    warehouse.replace("eval_sensor_truth", truth)
    warehouse.execute(
        "CREATE TABLE IF NOT EXISTS runs (run_id VARCHAR, graph VARCHAR, variables_json VARCHAR,"
        " started_at TIMESTAMPTZ, finished_at TIMESTAMPTZ, status VARCHAR)"
    )
    add_run(warehouse, OLD_RUN, datetime(2026, 1, 1, tzinfo=UTC), peak_month=2, minimum_served=0.50,
            cheapest="naive", alerts=["CS-S-1"], lost={"CS-S-2": ("pipeline", 0.25, "rul alert")},
            top_offer="O1", worst_variance_month=0, flood_premium=0.75,
            capacity_ceiling=0.60, capacity_limits="pipeline",
            month_ahead_scores={"seasonal_naive": (0.04, 0.05), "hdd_linear": (0.07, -0.01), "gbm": (0.08, 0.01)})
    add_run(warehouse, NEW_RUN, datetime(2026, 2, 1, tzinfo=UTC), peak_month=5, minimum_served=0.97,
            cheapest="optimised", alerts=["CS-N-1", "CS-C-2"],
            lost={"CS-N-1": ("pipeline", 0.25, "rul alert"), "LNG-A": ("peaking", 0.60, "flood depth 0.8 m")},
            top_offer="O3", worst_variance_month=3, flood_premium=0.40,
            capacity_ceiling=0.97, capacity_limits="pipeline, peaking",
            month_ahead_scores={"seasonal_naive": (0.09, -0.03), "hdd_linear": (0.06, 0.02), "gbm": (0.05, -0.01)})


def _recsys_gold(warehouse: Warehouse) -> None:
    customers = pd.DataFrame({
        "customer_id": [f"C{i}" for i in range(1, 7)],
        "segment": ["residential"] * 4 + ["commercial"] * 2,
        "town": ["Quincy", "Lynn", "Salem", "Newton", "Boston", "Everett"],
        "home_age_years": [10, 40, 70, 25, 15, 55],
        "floor_area_sqft": [1500, 1800, 2200, 1700, 9000, 12000],
        "heating_system": ["gas_furnace"] * 6,
        "income_tier": ["mid"] * 6,
        "annual_therms": [800, 1100, 1300, 900, 5000, 7000],
        "signup_date": [date(2020, 1, 1)] * 6,
        "source": ["synthetic"] * 6,
    })
    offers = pd.DataFrame({
        "offer_id": ["O1", "O2", "O3", "O4"],
        "category": ["rebate", "audit", "thermostat", "heat_pump"],
        "title": ["Furnace rebate", "Home energy audit", "Smart thermostat", "Heat pump upgrade"],
        "annual_therm_savings": [120.0, 60.0, 90.0, 400.0],
        "upfront_cost_usd": [3000.0, 0.0, 150.0, 9000.0],
        "rebate_usd": [800.0, 0.0, 75.0, 2500.0],
        "launched_on": [date(2021, 1, 1)] * 4,
        "source": ["synthetic"] * 4,
    })
    events = [("C1", "O3", "view"), ("C1", "O3", "enroll"), ("C2", "O3", "enroll"), ("C3", "O1", "enroll"),
              ("C3", "O2", "click"), ("C4", "O1", "view"), ("C1", "O2", "enroll")]
    interactions = pd.DataFrame({
        "customer_id": [e[0] for e in events],
        "offer_id": [e[1] for e in events],
        "event": [e[2] for e in events],
        "ts": [datetime(2025, 1, 1 + i) for i in range(len(events))],
        "source": ["synthetic"] * len(events),
    })
    warehouse.replace("dim_customer", customers)
    warehouse.replace("dim_offer", offers)
    warehouse.replace("fct_interactions", interactions)


def add_run(
    warehouse: Warehouse, run_id: str, started_at: datetime, *, peak_month: int, minimum_served: float,
    cheapest: str, alerts: list[str], lost: dict[str, tuple[str, float, str]], top_offer: str,
    worst_variance_month: int, flood_premium: float = 0.25, capacity_ceiling: float = 1.0,
    capacity_limits: str = "", month_ahead_scores: dict[str, tuple[float, float]] = MONTH_AHEAD_SCORES,
) -> None:
    """Record a run and the artifact rows it wrote, stamped with ``run_id`` like RunContext.save does."""
    warehouse.execute("INSERT INTO runs VALUES (?, 'test', '{}', ?, NULL, 'ok')", [run_id, started_at])

    nomination = [1000.0 + 10 * i for i in range(12)]
    nomination[peak_month] = 5000.0
    plan = pd.DataFrame({
        "month": list(MONTHS),
        "nomination_mmcf": nomination,
        "peaking_active": [i in (peak_month, peak_month + 1) for i in range(12)],
        "mean_demand_mmcf": [900.0] * 12,
        "pipeline_cap_mmcf": [3000.0] * 12,
        "peaking_cap_mmcf": [300.0] * 12,
        "storage_cap_mmcf": [2000.0] * 12,
        "citygate_price": [4.0] * 12,
        "expected_storage_withdrawn_mmcf": [100.0] * 12,
        "expected_storage_injected_mmcf": [50.0] * 12,
        "expected_peaking_mmcf": [10.0] * 12,
        # The month with the most unserved gas differs between the runs.
        "expected_unserved_mmcf": [20.0 if i == peak_month else 0.0 for i in range(12)],
    })
    derates = pd.DataFrame(
        [{"asset_id": a, "resource": r, "month": MONTHS[0], "lost_fraction": f, "reason": why}
         for a, (r, f, why) in lost.items()]
        + [{"asset_id": "STOR-1", "resource": "storage", "month": MONTHS[0], "lost_fraction": 0.0, "reason": "none"}]
    )
    recommendations = pd.DataFrame({
        "customer_id": ["C1", "C2", "C3"] * 2,
        "offer_id": [top_offer] * 3 + ["O4"] * 3,
        "rank": [1, 1, 1, 2, 2, 2],
        "score": [0.9] * 3 + [0.5] * 3,
        "enroll_probability": [0.4] * 3 + [0.1] * 3,
    })
    strategies = pd.DataFrame({
        "strategy": ["optimised", "naive"],
        "expected_cost_musd": [100.0 if cheapest == "optimised" else 130.0, 100.0 if cheapest == "naive" else 130.0],
        "served_fraction": [0.99, 0.98],
        "lowest_served_fraction": [minimum_served, minimum_served - 0.05],
    })
    strategies["flood_risk_premium_musd"] = [flood_premium, 2 * flood_premium]
    strategies["expected_cost_without_flood_risk_musd"] = (
        strategies["expected_cost_musd"] - strategies["flood_risk_premium_musd"]
    )
    surge_capacity = pd.DataFrame({
        "surge_m": [0.0, 3.0], "probability": [0.9, 0.1], "month": [MONTHS[4]] * 2,
        "pipeline_lost": [0.0, 0.0], "peaking_lost": [0.0, 0.6], "storage_lost": [0.0, 0.0],
    })
    surge_outcomes = pd.DataFrame({
        "scenario": [0, 0], "weather_year": [2015, 2015], "surge_m": [0.0, 3.0], "probability": [0.9, 0.1],
        "total_cost_musd": [100.0, 110.0], "unserved_mmcf": [0.0, 5.0], "served_fraction": [0.999, minimum_served],
        "peaking_mmcf": [0.0, 10.0],
        # Only the surge can be short of capacity, so its row holds the lowest ceiling.
        "capacity_bound_served_fraction": [1.0, capacity_ceiling],
        "capacity_bound_unserved_mmcf": [0.0, 1000 * (1 - capacity_ceiling)],
        "capacity_bound_limits": ["", capacity_limits],
    })
    backtest = pd.DataFrame([
        {"model": model, "horizon_days": horizon, "month_ahead_mape": mape, "month_ahead_bias": bias}
        for model, (mape, bias) in month_ahead_scores.items()
        for horizon in (1, 30)
    ])
    outcomes = pd.DataFrame({
        "scenario": [0, 1], "weather_year": [2015, 2016], "total_cost_musd": [100.0, 140.0],
        "unserved_mmcf": [0.0, 5.0], "served_fraction": [0.999, minimum_served],
        "peaking_mmcf": [0.0, 10.0], "storage_withdrawn_mmcf": [0.0, 20.0], "surplus_resold_mmcf": [0.0, 0.0],
    })
    health = pd.DataFrame({
        "asset_id": ["CS-N-1", "CS-C-2", "CS-S-1"],
        "predicted_rul_cycles": [12.0, 20.0, 150.0],
        "anomaly_score": [0.9, 0.8, 0.1],
        "is_alert": [a in alerts for a in ("CS-N-1", "CS-C-2", "CS-S-1")],
        "as_of": [date(2026, 11, 1)] * 3,
    })
    variance_values = [-1.0, -2.0, -3.0, -4.0]
    variance_values[worst_variance_month % 4] = -9.0
    variance = pd.DataFrame({
        "month": [MONTHS[i] for i in range(4)],
        "weather_effect_musd": variance_values, "volume_effect_musd": [0.0] * 4, "mix_effect_musd": [0.0] * 4,
        "price_effect_musd": [0.0] * 4, "total_variance_musd": variance_values,
    })
    # CS-N-1 stays in its usual month; the plan moves CS-C-2 two months earlier.
    maintenance = pd.DataFrame({
        "asset_id": ["CS-N-1", "CS-C-2"],
        "earliest_month": [MONTHS[0], MONTHS[2]],
        "latest_month": [MONTHS[1], MONTHS[5]],
        "rule_month": [MONTHS[1], MONTHS[5]],
        "chosen_month": [MONTHS[1], MONTHS[3]],
        "share": [0.08, 0.08],
    })
    # Every site together is worth more than any one, so a query that keeps that row gets the wrong answer. The
    # site worth most differs between the runs.
    other_site_value = 0.90 if run_id == OLD_RUN else 0.10
    site_protection = pd.DataFrame({
        "asset_id": ["LNG-A", "LNG-B", "every site"],
        "resource": ["peaking", "peaking", None],
        "protected_cost_musd": [99.5, 100.0 - other_site_value, 99.0],
        "value_musd": [0.50, other_site_value, 1.50],
        "lowest_served_fraction": [0.99, 0.98, 0.99],
    })
    # The extra cost of planning for an average winter differs between the runs.
    weather_information = pd.DataFrame({
        "plan": ["optimised", "mean_weather", "perfect_weather_foresight"],
        "expected_cost_musd": [100.0, 107.0 if run_id == OLD_RUN else 102.5, 99.0],
    })
    # Only the latest run's capacity rules the target out with nothing protected.
    old = run_id == OLD_RUN
    service_target = pd.DataFrame({
        "asset_id": ["no site", "LNG-A"],
        "status": ["met" if old else "ceiling_short", "met"],
        "ceiling_served_fraction": [1.0 if old else 0.97, 0.99],
        "expected_cost_musd": [101.0 if old else None, 99.6],
    })
    break_even = pd.DataFrame({
        "input": ["Pipeline capacity", "Demand level"],
        "source": ["synthetic", "real"],
        "direction": ["up", "down"],
        "ceiling_move": [0.05 if old else 0.003, 0.002],
        "plan_move": [0.05 if old else 0.003, 0.002],
        "cost_musd": [101.0, 99.0],
        "added_cost_musd": [1.0, -1.0],
        "relative_gap": [0.0, 0.0],
        "status": ["found", "found"],
    })
    frames = {
        "art_supply_plan": plan, "art_maintenance_schedule": maintenance, "art_capacity_derates": derates,
        "art_recommendations": recommendations,
        "art_plan_strategies": strategies, "art_plan_outcomes": outcomes, "art_asset_health": health,
        "art_revenue_variance": variance, "art_capacity_surge_states": surge_capacity,
        "art_plan_surge_outcomes": surge_outcomes, "art_forecast_backtest": backtest,
        "art_site_protection": site_protection, "art_weather_information": weather_information,
        "art_service_target": service_target, "art_break_even": break_even,
    }
    for table, frame in frames.items():
        stamped = frame.copy()
        stamped.insert(0, "artifact_id", f"{table}-{run_id}")
        stamped.insert(0, "run_id", run_id)
        warehouse.append(table, stamped)
