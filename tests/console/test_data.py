import pandas as pd
import pytest

from citygate.console import data
from citygate.core.warehouse import Warehouse
from tests.console.small_run import NEW, OLD, set_weather_year_count


def test_the_latest_run_is_resolved_unless_one_is_requested(small_settings):
    with Warehouse(small_settings.warehouse_path, read_only=True) as warehouse:
        assert data.resolve_run_id(warehouse, None) == NEW
        assert data.resolve_run_id(warehouse, OLD) == OLD
        assert data.resolve_run_id(warehouse, "nope") is None


def test_each_query_reads_only_its_own_run(small_settings):
    with Warehouse(small_settings.warehouse_path, read_only=True) as warehouse:
        old = data.plan_by_month(warehouse, OLD)["nomination_mmcf"].tolist()
        new = data.plan_by_month(warehouse, NEW)["nomination_mmcf"].tolist()
        assert (old, new) == ([100.0, 300.0, 200.0], [200.0, 600.0, 400.0])
        assert data.program_reduction_mmcf(warehouse, OLD) == 6.0
        assert data.program_reduction_mmcf(warehouse, NEW) == 12.0


def test_a_plan_written_before_the_monthly_flows_reads_with_them_blank():
    with Warehouse() as warehouse:
        warehouse.execute(
            "CREATE TABLE art_supply_plan AS SELECT 'old' AS run_id, DATE '2027-01-01' AS month, "
            "100.0 AS nomination_mmcf"
        )
        plan = data.plan_by_month(warehouse, "old")
    assert plan["nomination_mmcf"].tolist() == [100.0]
    assert plan["expected_peaking_mmcf"].isna().all()


def test_derates_sum_by_asset_and_reason(small_settings):
    with Warehouse(small_settings.warehouse_path, read_only=True) as warehouse:
        derates = data.derates(warehouse, NEW)
    assert list(derates.itertuples(index=False, name=None)) == [
        ("CS-A", "pipeline", "overhaul", 0.2),
        ("CS-A", "pipeline", "anomaly_alert", 0.1),
        ("CS-B", "pipeline", "overhaul", 0.5),
    ]


def test_a_table_the_run_never_wrote_reads_as_empty():
    with Warehouse() as warehouse:
        assert data.plan_by_month(warehouse, "any").empty
        assert data.program_reduction_mmcf(warehouse, "any") is None
        assert data.resolve_run_id(warehouse, None) is None
        assert data.load_lineage(warehouse, "any").upstream("a") == []


def test_lineage_lists_everything_upstream_nearest_first(small_settings):
    with Warehouse(small_settings.warehouse_path, read_only=True) as warehouse:
        lineage = data.load_lineage(warehouse, NEW)
    upstream = lineage.upstream(f"{NEW}-brief")
    assert [(u.node_type, u.depth) for u in upstream] == [
        ("decision.plan", 1),
        ("forecast.train", 2),
        ("lakehouse.build", 2),
    ]
    assert lineage.upstream(f"{NEW}-lake") == []
    assert lineage.has(f"{NEW}-brief") and not lineage.has(f"{OLD}-brief")


def test_a_diamond_in_the_graph_lists_the_shared_input_once(small_settings):
    with Warehouse(small_settings.warehouse_path, read_only=True) as warehouse:
        lineage = data.load_lineage(warehouse, NEW)
    ids = [u.artifact_id for u in lineage.upstream(f"{NEW}-plan")]
    assert sorted(ids) == [f"{NEW}-forecast", f"{NEW}-lake"]


def test_plain_makes_warehouse_values_json_safe():
    frame = pd.DataFrame({"when": pd.to_datetime(["2027-02-01"]), "x": [float("nan")], "n": [3]})
    assert data.records(frame) == [{"when": "2027-02-01", "x": None, "n": 3}]
    assert data.plain(pd.Timestamp("2027-02-01 06:30")) == "2027-02-01T06:30:00"


def test_load_run_gathers_every_table_the_console_shows(small_settings):
    with Warehouse(small_settings.warehouse_path, read_only=True) as warehouse:
        view = data.load_run(warehouse, NEW)
    assert len(view.strategies) == 2 and len(view.plan) == 3 and len(view.forecast) == 4
    assert view.health["is_alert"].tolist() == [True, False]
    assert view.flood["max_depth_m"].tolist() == [1.5, 0.0]
    assert view.findings.loc[view.findings["asset_id"] == "CS-A", "photos"].iloc[0] == 2


def test_surge_states_give_the_worst_months_loss_and_the_plans_cost_in_each(small_settings):
    with Warehouse(small_settings.warehouse_path, read_only=True) as warehouse:
        states = data.surge_states(warehouse, NEW)
    assert states["surge_m"].tolist() == [0.0, 3.0]
    assert states["probability"].tolist() == [0.9, 0.1]
    assert states["peaking_lost"].tolist() == [0.0, 0.6]
    assert states["expected_cost_musd"].tolist() == [18.0, 30.0]


def test_strategies_of_a_run_from_before_flood_risk_read_with_no_premium():
    with Warehouse() as warehouse:
        old = {"run_id": ["r"], "strategy": ["optimised"], "expected_cost_musd": [1.0], "served_fraction": [1.0]}
        warehouse.replace("art_plan_strategies", pd.DataFrame(old))
        strategies = data.strategies(warehouse, "r")
        assert data.flood_risk_premium_musd(strategies) is None
        assert data.surge_states(warehouse, "r").empty


def test_the_ceiling_is_the_lowest_of_any_case_with_what_the_target_lacks_there(small_settings):
    with Warehouse(small_settings.warehouse_path, read_only=True) as warehouse:
        ceiling = data.capacity_ceiling(data.surge_cases(warehouse, NEW))
        older = data.capacity_ceiling(data.surge_cases(warehouse, OLD))
    assert ceiling.lowest_served_fraction == 0.97
    assert ceiling.shortfall_mmcf == pytest.approx(2.0)  # 6 short of 200 demanded, and the target allows 4
    assert ceiling.limits == "pipeline, peaking"
    assert older is None
    assert data.worst_case_is_capacity_limit(0.97, ceiling) is True
    assert data.worst_case_is_capacity_limit(0.95, ceiling) is False
    assert data.worst_case_is_capacity_limit(float("nan"), ceiling) is None
    assert data.worst_case_is_capacity_limit(0.97, older) is None


def test_month_ahead_scores_are_one_row_per_model():
    scores = {"model": ["b", "b", "a"], "month_ahead_mape": [0.2, 0.2, 0.1], "month_ahead_bias": [-0.1, -0.1, 0.1]}
    assert data.month_ahead_scores(pd.DataFrame(scores))["model"].tolist() == ["a", "b"]


def test_a_warehouse_from_before_the_worst_case_ceiling_and_month_ahead_scores_still_reads():
    with Warehouse() as warehouse:
        key = {"run_id": ["r"]}
        warehouse.replace("art_plan_strategies", pd.DataFrame(
            {**key, "strategy": ["optimised"], "expected_cost_musd": [1.0], "served_fraction": [1.0]}
        ))
        warehouse.replace("art_capacity_surge_states", pd.DataFrame(
            {**key, "surge_m": [0.0], "probability": [1.0], "pipeline_lost": [0.0], "peaking_lost": [0.0],
             "storage_lost": [0.0]}
        ))
        warehouse.replace("art_plan_surge_outcomes", pd.DataFrame(
            {**key, "weather_year": [2015], "surge_m": [0.0], "total_cost_musd": [1.0], "served_fraction": [1.0]}
        ))
        warehouse.replace("art_forecast_backtest", pd.DataFrame(
            {**key, "model": ["gbm"], "horizon_days": [7], "mase": [0.3], "coverage_80": [0.8], "folds": [6],
             "drift_psi": [0.1]}
        ))
        view = data.load_run(warehouse, "r")
    assert view.strategies["lowest_served_fraction"].isna().all()
    assert view.capacity_ceiling is None
    assert view.surge_states["ceiling_served_fraction"].isna().all()
    assert data.month_ahead_scores(view.backtest).empty


def test_an_overhaul_schedule_written_before_kept_usual_date_still_loads(tmp_path):
    with Warehouse(tmp_path / "old.duckdb") as warehouse:
        warehouse.replace("art_maintenance_schedule", pd.DataFrame({
            "run_id": ["r"], "asset_id": ["CS-A"], "earliest_month": ["2027-01-01"], "latest_month": ["2027-02-01"],
            "rule_month": ["2027-02-01"], "chosen_month": ["2027-01-01"], "share": [0.1],
        }))
        schedule = data.maintenance_schedule(warehouse, "r")
    assert list(schedule["asset_id"]) == ["CS-A"]
    assert schedule["kept_usual_date"].isna().all()


def test_a_run_in_which_no_site_floods_reads_the_every_site_row_alone():
    with Warehouse() as warehouse:
        warehouse.replace("art_site_protection", pd.DataFrame({
            "run_id": ["r"], "asset_id": ["every site"], "resource": [None], "protected_cost_musd": [1.0],
            "value_musd": [0.0], "lowest_served_fraction": [1.0],
        }))
        assert data.site_protection(warehouse, "r")["asset_id"].tolist() == ["every site"]
        assert data.site_protection(warehouse, "other").empty


def test_the_service_target_lists_nothing_protected_first_and_every_site_last(small_settings):
    with Warehouse(small_settings.warehouse_path, read_only=True) as warehouse:
        assert data.service_target(warehouse, NEW)["asset_id"].tolist() == ["no site", "LNG-A", "LNG-B", "every site"]
        assert data.service_target(warehouse, OLD).empty
    with Warehouse() as warehouse:
        assert data.service_target(warehouse, "any").empty


def test_the_weather_year_count_is_the_years_replayed_not_the_years_asked_for(small_settings):
    scenarios = pd.DataFrame({"run_id": NEW, "scenario": [0, 0, 1, 1, 2, 2]})
    set_weather_year_count(small_settings, NEW, 40)
    with Warehouse(small_settings.warehouse_path) as warehouse:
        warehouse.replace("art_demand_scenarios", scenarios)

        assert data.weather_year_count(warehouse, NEW) == 3
        # A run that stored no scenarios still has the number it was given.
        assert data.weather_year_count(warehouse, OLD) == 30


def test_the_break_even_moves_list_the_least_move_first(small_settings):
    with Warehouse(small_settings.warehouse_path) as warehouse:
        assert data.break_even(warehouse, NEW)["input"].tolist() == [
            "Demand level", "Pipeline capacity", "Storage capacity",
        ]
        assert data.break_even(warehouse, OLD).empty
