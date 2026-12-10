import pandas as pd

from citygate.console import data
from citygate.core.warehouse import Warehouse
from tests.console.small_run import NEW, OLD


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
