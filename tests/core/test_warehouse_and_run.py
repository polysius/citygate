from datetime import date

import numpy as np
import pandas as pd

from citygate.core.contracts import ScenarioSet, plan_months
from citygate.core.run import RunContext
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse


def test_append_matches_columns_by_name_and_adds_new_ones():
    with Warehouse() as wh:
        wh.append("t", pd.DataFrame({"a": [1], "b": ["x"]}))
        wh.append("t", pd.DataFrame({"b": ["y"], "a": [2], "c": [3.5]}))
        rows = wh.query("SELECT a, b, c FROM t ORDER BY a")
    assert rows["b"].tolist() == ["x", "y"]
    assert rows["c"].isna().tolist() == [True, False]


def test_replace_overwrites():
    with Warehouse() as wh:
        wh.replace("t", pd.DataFrame({"a": [1, 2]}))
        wh.replace("t", pd.DataFrame({"a": [3]}))
        assert wh.query("SELECT a FROM t")["a"].tolist() == [3]


def _scenarios() -> ScenarioSet:
    return ScenarioSet(
        months=plan_months(date(2026, 9, 1)), weather_years=(2001,),
        residential_mmcf=np.ones((1, 12)), commercial_mmcf=np.ones((1, 12)),
    )


def test_save_persists_rows_and_lineage_once(tmp_path):
    with Warehouse() as wh:
        run = RunContext(Settings(data_dir=tmp_path), wh, run_id="r1", graph_name="g")
        run.start()
        upstream, downstream = _scenarios(), _scenarios()
        run.save(upstream, node_id=1, node_type="a", consumed=[])
        run.save(downstream, node_id=2, node_type="b", consumed=[upstream])
        run.save(downstream, node_id=2, node_type="b", consumed=[upstream])
        run.finish("ok")

        assert len(wh.query("SELECT * FROM art_demand_scenarios")) == 24
        lineage = wh.query("SELECT * FROM lineage")
        assert lineage[["artifact_id", "consumed_artifact_id"]].values.tolist() == [[downstream.id, upstream.id]]
        assert wh.query("SELECT status FROM runs")["status"].tolist() == ["ok"]
        assert run.latest("ScenarioSet") is downstream


def test_a_column_first_written_with_only_nulls_takes_the_type_of_later_values():
    from datetime import date

    with Warehouse() as wh:
        wh.append("t", pd.DataFrame({"a": [1], "storm_month": [None]}))
        wh.append("t", pd.DataFrame({"a": [2], "storm_month": [date(2027, 1, 1)]}))
        rows = wh.query("SELECT a, storm_month FROM t ORDER BY a")
    assert rows["storm_month"].isna().tolist() == [True, False]
