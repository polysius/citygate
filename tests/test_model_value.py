"""A folded model is judged by what its errors cost the supply decision, on a two-compressor twin."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate import model_value as mv
from citygate.assets.capacity import OVERHAUL_DAYS
from citygate.assets.health import assess_health
from citygate.core.contracts import AssetHealth, FloodImpact, InspectionFindings, SupplyTerms, plan_months
from citygate.core.warehouse import Warehouse
from tests.assets.fleets import run_to_failure_fleet

MONTHS = plan_months(date(2026, 9, 1))
JANUARY = 4


def _decision(demand_by_month=None):
    """Demand peaks in September, the month the repairs fall in, so that losing pipeline there costs money."""
    demand = np.full(12, 500.0)
    demand[0] = demand[JANUARY] = 1200.0
    demand = demand if demand_by_month is None else demand_by_month
    return mv.Decision(
        assets=pd.DataFrame({"asset_id": ["CS-1", "CS-2"], "resource": "pipeline", "capacity_share": [0.5, 0.5]}),
        months=MONTHS,
        flood=FloodImpact(surge_m=0.0, storm_month=None, frame=pd.DataFrame(columns=["asset_id", "max_depth_m"])),
        terms=SupplyTerms(
            values={
                "pipeline_capacity_mmcf": 1000.0, "storage_capacity_mmcf": 500.0, "peaking_capacity_mmcf": 200.0,
                "pipeline_min_take_fraction": 0.3, "storage_injection_fee_per_mcf": 0.15,
                "storage_withdrawal_fee_per_mcf": 0.1, "peaking_price_multiple": 2.0, "peaking_standby_fee_musd": 0.1,
                "unserved_penalty_per_mcf": 60.0, "surplus_resale_fraction": 0.5,
            },
            citations={},
        ),
        demand=np.stack([demand, demand * 1.05]),
        prices=np.linspace(4.0, 6.0, 12),
    )


def _health(rul_cycles=(125.0, 125.0)):
    return AssetHealth(
        as_of=date(2026, 8, 31),
        frame=pd.DataFrame({
            "asset_id": ["CS-1", "CS-2"], "predicted_rul_cycles": list(rul_cycles), "anomaly_score": 0.0,
            "is_alert": False,
        }),
        metrics=pd.DataFrame(columns=list(AssetHealth.METRIC_COLUMNS)),
    )


def _findings(defect="clean"):
    return InspectionFindings(
        frame=pd.DataFrame({
            "image_id": ["p1"], "asset_id": ["CS-1"], "predicted_class": [defect], "confidence": [1.0],
        }),
        metrics=pd.DataFrame(columns=list(InspectionFindings.METRIC_COLUMNS)),
    )


def test_a_view_identical_to_the_truth_costs_nothing_extra():
    truth = mv.AssetReading(_health((60.0, 125.0)), _findings("crack"))

    values = mv.value_views(_decision(), truth, {(mv.INSPECTION, "same"): truth}).set_index("model")

    assert values.loc["same", "added_cost_musd"] == pytest.approx(0.0, abs=1e-6)
    assert values.loc["same", "expected_cost_musd"] == pytest.approx(values.loc[mv.TRUTH, "expected_cost_musd"])


def test_the_truth_plan_costs_on_true_capacity_what_it_expected_to():
    decision, truth = _decision(), mv.AssetReading(_health((60.0, 2.0)), _findings("crack"))

    plan = mv.commit_plan(decision, truth)

    assumptions = mv.assumptions_from_terms(decision.terms, decision.capacity(truth))
    expected = mv.solve_supply_plan(decision.demand, decision.prices, assumptions).expected_cost_musd
    assert mv.cost_on_truth(decision, plan, truth).expected_cost_musd == pytest.approx(expected, abs=1e-3)


def test_missing_a_long_repair_costs_and_serves_no_better_than_knowing_it():
    truth = mv.AssetReading(_health(), _findings("crack"))
    views = {(mv.INSPECTION, "misses"): mv.AssetReading(_health(), _findings("clean"))}

    values = mv.value_views(_decision(), truth, views).set_index("model")

    # The missed crack's nomination is paid for and does not arrive, so the error has a price.
    assert values.loc["misses", "added_cost_musd"] > 0.1
    assert values.loc["misses", "lowest_served_fraction"] <= values.loc[mv.TRUTH, "lowest_served_fraction"] + 1e-9


@pytest.mark.parametrize(
    ("committed_start", "true_end_of_life", "work"),
    [
        (50, 200, (50, OVERHAUL_DAYS)),  # in time
        (50, None, (50, OVERHAUL_DAYS)),  # not needed this year, done as committed
        (150, 120, (120, 30 + OVERHAUL_DAYS)),  # too late: out from the failure until the overhaul ends
        (None, 120, (120, OVERHAUL_DAYS)),  # missed
        (None, None, None),
    ],
)
def test_the_overhaul_timing_rule(committed_start, true_end_of_life, work):
    assert mv.overhaul_work(committed_start, true_end_of_life) == work


def test_a_too_late_overhaul_takes_the_unit_out_from_its_true_end_of_life():
    decision = _decision()
    truth = mv.AssetReading(_health((31.0, 125.0)), _findings())  # fails on day 123, early January
    late = mv.commit_plan(decision, mv.AssetReading(_health((60.0, 125.0)), _findings()))

    late_cost = mv.cost_on_truth(decision, late, truth).expected_cost_musd
    on_time_cost = mv.cost_on_truth(decision, mv.commit_plan(decision, truth), truth).expected_cost_musd

    assert late.overhaul_starts["CS-1"] > 123
    assert late_cost > on_time_cost


def test_an_overdue_overhaul_stays_under_way_from_the_first_day():
    decision, overdue = _decision(), mv.AssetReading(_health((1.0, 125.0)), _findings())

    plan = mv.commit_plan(decision, overdue)

    assert plan.overdue == {"CS-1"}
    assert plan.overhaul_starts == {}
    healthy = mv.AssetReading(_health(), _findings())
    assert mv.cost_on_truth(decision, plan, healthy).expected_cost_musd > (
        mv.cost_on_truth(decision, mv.commit_plan(decision, healthy), healthy).expected_cost_musd
    )


def test_the_linear_view_differs_from_the_run_only_in_remaining_life(tmp_path):
    """It fits the detector again, which must raise the run's own alerts or the added cost would mix two changes."""
    history = run_to_failure_fleet(12, life_range=(150, 250))
    # Turbines still running: cut off at various ages, the oldest close to failure.
    units = run_to_failure_fleet(6, seed=1, life_range=(150, 250)).groupby("unit_id")
    current = pd.concat(
        [unit.iloc[: len(unit) - left] for (_, unit), left in zip(units, (2, 20, 60, 90, 110, 120), strict=True)]
    ).assign(fleet="current")
    frame, metrics = assess_health(history, current, seed=7)
    run_health = AssetHealth(as_of=date(2026, 8, 31), frame=frame, metrics=metrics)

    with Warehouse(tmp_path / "warehouse.duckdb") as warehouse:
        warehouse.replace("fct_sensor_readings", pd.concat([history, current]).assign(source="synthetic"))
        linear = mv._linear_health(warehouse, 7, run_health)

    assert run_health.frame["is_alert"].any() and not run_health.frame["is_alert"].all()
    same = ["asset_id", "anomaly_score", "is_alert"]
    pd.testing.assert_frame_equal(linear.frame[same], run_health.frame[same])
    assert not np.allclose(linear.frame["predicted_rul_cycles"], run_health.frame["predicted_rul_cycles"])
