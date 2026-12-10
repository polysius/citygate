import numpy as np
import pytest

from citygate.core.contracts import Recommendations
from citygate.graph.model import NodeRegistry, Primitive
from citygate.graph.testing import run_node
from citygate.recsys.nodes import register
from citygate.recsys.synth import make_world
from tests.recsys.conftest import load_world


@pytest.fixture
def registry():
    registry = NodeRegistry()
    register(registry)
    return registry


def test_node_pins_match_the_brief(registry):
    recommend, uptake = registry.find("recsys.recommend"), registry.find("recsys.uptake")
    assert [(p.name, p.type) for p in recommend.inputs] == [("exec", Primitive.EXEC), ("lakehouse", "LakehouseBuild")]
    assert [(p.name, p.type) for p in recommend.outputs] == [("then", Primitive.EXEC),
                                                             ("recommendations", "Recommendations")]
    assert [(p.name, p.type) for p in uptake.inputs] == [
        ("exec", Primitive.EXEC), ("recommendations", "Recommendations"), ("lakehouse", "LakehouseBuild"),
        ("uptake_scale", "float")]
    assert uptake.inputs[3].default == 1.0
    assert [p.name for p in uptake.outputs] == ["then", "adjustment"]


def test_recommend_then_uptake_through_the_warehouse(registry, run_context):
    customers, offers, events = make_world(5, 800, 130)
    load_world(run_context.warehouse, customers, offers, events)
    out = run_node(registry.find("recsys.recommend"), run_context)["recommendations"]
    assert isinstance(out, Recommendations)
    assert set(out.metrics["model"]) >= {"popularity", "als", "two_stage_ranker"}
    assert run_context.warehouse.query("SELECT count(*) AS n FROM art_recommendations")["n"][0] == len(out.frame)

    adjustment = run_node(registry.find("recsys.uptake"), run_context, {"recommendations": out})["adjustment"]
    assert adjustment.residential_reduction_mmcf.sum() > 0
    stored = run_context.warehouse.query("SELECT count(*) AS n FROM art_demand_adjustment")["n"][0]
    assert stored == len(adjustment.detail)
    lineage = run_context.warehouse.query("SELECT consumed_artifact_id FROM lineage")
    assert out.id in set(lineage["consumed_artifact_id"])


def test_changing_the_interactions_upstream_changes_the_demand_reduction(registry, run_context):
    """Drop every enrolment from one offer category's log and the recommended mix, and so the reduction, moves."""
    customers, offers, events = make_world(5, 800, 130)
    reductions = []
    heat_pump = offers.loc[offers["category"] == "heat_pump_rebate", "offer_id"]
    for log in (events, events[~events["offer_id"].isin(heat_pump)]):
        load_world(run_context.warehouse, customers, offers, log)
        recs = run_node(registry.find("recsys.recommend"), run_context)["recommendations"]
        adjustment = run_node(registry.find("recsys.uptake"), run_context, {"recommendations": recs})["adjustment"]
        reductions.append(adjustment.residential_reduction_mmcf)
    assert not np.allclose(*reductions)
