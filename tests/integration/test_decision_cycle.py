"""The proof that citygate is one system: change what one module emits and the supply decision moves.

One full run of graphs/decision_cycle.json is shared by every test here. The perturbation
tests then re-run only the nodes downstream of the change, through the same node functions
the graph calls, against that run's warehouse.
"""

from __future__ import annotations

import shutil
from calendar import monthrange
from collections.abc import Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest

from citygate.core.contracts import Artifact, Capacity, FloodImpact, SupplyPlan
from citygate.core.run import RunContext
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.graph import load_graph, save_graph
from citygate.graph.testing import run_node
from citygate.pipeline import DECISION_CYCLE, build_decision_cycle, run_pipeline
from citygate.registry import build_registry

REAL_DIR = Settings.from_env().real_dir


@dataclass
class Baseline:
    settings: Settings
    warehouse: Warehouse
    run: RunContext

    def artifact(self, kind: str) -> Artifact:
        found = self.run.latest(kind)
        assert found is not None, f"the run saved no {kind}"
        return found

    def rerun(self, node_type: str, **inputs) -> dict:
        """Run one node again in a fresh run over the same warehouse, with the given inputs."""
        run = RunContext(self.settings, self.warehouse, graph_name="perturbation")
        run.start()
        defaults = {"lakehouse": self.artifact("LakehouseBuild")}
        return run_node(build_registry().find(node_type), run, {**defaults, **inputs})


@pytest.fixture(scope="module")
def baseline(tmp_path_factory) -> Iterator[Baseline]:
    data_dir = tmp_path_factory.mktemp("citygate-data")
    shutil.copytree(REAL_DIR, data_dir / "real")
    settings = Settings(data_dir=data_dir)
    with Warehouse(settings.warehouse_path) as warehouse:
        outcome = run_pipeline(settings, DECISION_CYCLE, warehouse=warehouse)
        assert outcome.result.status == "ok", outcome.result.error
        yield Baseline(settings, warehouse, outcome.run)


def test_the_saved_graph_is_what_the_builder_writes():
    registry = build_registry()
    assert save_graph(load_graph(DECISION_CYCLE, registry)) == save_graph(build_decision_cycle(registry))


def test_one_run_writes_every_artifact_and_a_brief(baseline):
    kinds = set(baseline.warehouse.query(
        "SELECT kind FROM artifacts WHERE run_id = ?", [baseline.run.run_id]
    )["kind"])
    assert kinds == {
        "LakehouseBuild", "Forecast", "ScenarioSet", "DocIndex", "SupplyTerms", "AssetHealth", "InspectionFindings",
        "FloodImpact", "Capacity", "Recommendations", "DemandAdjustment", "SupplyPlan", "VarianceReport", "Brief",
    }
    brief = baseline.artifact("Brief")
    assert (baseline.settings.data_dir / "out").exists()
    assert "<h2" in Path(brief.path).read_text(encoding="utf-8")


def test_the_plan_traces_back_through_every_module_to_the_lakehouse(baseline):
    lineage = baseline.warehouse.query(
        "SELECT artifact_id, consumed_artifact_id FROM lineage WHERE run_id = ?", [baseline.run.run_id]
    )
    kinds = baseline.warehouse.query(
        "SELECT artifact_id, kind FROM artifacts WHERE run_id = ?", [baseline.run.run_id]
    ).set_index("artifact_id")["kind"]
    parents = lineage.groupby("artifact_id")["consumed_artifact_id"].apply(set).to_dict()

    upstream, frontier = set(), {baseline.artifact("SupplyPlan").id}
    while frontier:
        frontier = set().union(*(parents.get(a, set()) for a in frontier)) - upstream
        upstream |= frontier
    assert {kinds[a] for a in upstream} == {
        "LakehouseBuild", "Forecast", "ScenarioSet", "DocIndex", "SupplyTerms", "AssetHealth",
        "InspectionFindings", "FloodImpact", "Capacity", "Recommendations", "DemandAdjustment",
    }


def _plan_with(baseline: Baseline, **replacements) -> SupplyPlan:
    inputs = {
        "scenarios": baseline.artifact("ScenarioSet"),
        "adjustment": baseline.artifact("DemandAdjustment"),
        "terms": baseline.artifact("SupplyTerms"),
        "capacity": baseline.artifact("Capacity"),
        **replacements,
    }
    return baseline.rerun("decision.plan", **inputs)["plan"]


def test_without_the_efficiency_programs_the_plan_costs_more(baseline):
    no_uptake = baseline.rerun(
        "recsys.uptake", recommendations=baseline.artifact("Recommendations"), uptake_scale=0.0
    )["adjustment"]
    assert no_uptake.residential_reduction_mmcf.sum() == 0
    assert baseline.artifact("DemandAdjustment").residential_reduction_mmcf.sum() > 0
    without_programs = _plan_with(baseline, adjustment=no_uptake)
    assert without_programs.expected_cost_musd > baseline.artifact("SupplyPlan").expected_cost_musd


def test_a_storm_surge_takes_out_the_estuary_plant_and_moves_the_plan(baseline):
    flood = baseline.rerun("hazard.flood", surge_m=3.0, storm_month_index=4)["flood"]
    assert flood.frame.set_index("asset_id").loc["LNG-A", "max_depth_m"] >= 0.3
    capacity = baseline.rerun(
        "assets.capacity",
        health=baseline.artifact("AssetHealth"), findings=baseline.artifact("InspectionFindings"), flood=flood,
    )["capacity"]
    assert capacity.peaking[4] < baseline.artifact("Capacity").peaking[4]

    stormy = _plan_with(baseline, capacity=capacity)
    calm = baseline.artifact("SupplyPlan")
    assert stormy.by_month["peaking_cap_mmcf"].iloc[4] < calm.by_month["peaking_cap_mmcf"].iloc[4]
    assert stormy.expected_cost_musd >= calm.expected_cost_musd


def _capacity_from(baseline: Baseline, flood: FloodImpact) -> Capacity:
    return baseline.rerun(
        "assets.capacity",
        health=baseline.artifact("AssetHealth"), findings=baseline.artifact("InspectionFindings"), flood=flood,
    )["capacity"]


def _flood_risk(baseline: Baseline, scale: float) -> FloodImpact:
    return baseline.rerun("hazard.flood", surge_m=0.0, storm_month_index=4, flood_risk_scale=scale)["flood"]


def test_the_base_plan_prices_the_flood_risk_of_every_surge_state(baseline):
    plan = baseline.artifact("SupplyPlan")
    optimised = plan.strategies.set_index("strategy").loc["optimised"]
    assert optimised["flood_risk_premium_musd"] > 0
    assert optimised["expected_cost_musd"] == pytest.approx(
        optimised["expected_cost_without_flood_risk_musd"] + optimised["flood_risk_premium_musd"]
    )
    assert plan.outcomes["total_cost_musd"].mean() == pytest.approx(plan.expected_cost_musd)
    by_state = plan.surge_outcomes.groupby("surge_m")["probability"].first()
    assert list(by_state.index) == [0.0, 1.0, 2.0, 3.0]
    assert by_state.sum() == pytest.approx(1.0)

    losses = baseline.warehouse.query(
        "SELECT surge_m, max(peaking_lost) AS peaking_lost FROM art_capacity_surge_states "
        "WHERE run_id = ? GROUP BY surge_m ORDER BY surge_m", [baseline.run.run_id]
    ).set_index("surge_m")["peaking_lost"]
    assert losses[0.0] == 0 and losses[3.0] > 0


def test_without_flood_risk_the_plan_is_the_one_with_no_hazard_at_all(baseline):
    capacity = _capacity_from(baseline, _flood_risk(baseline, 0.0))
    no_risk = _plan_with(baseline, capacity=capacity)
    no_hazard = _plan_with(baseline, capacity=replace(capacity, surge_states=(), without_flood=None))

    assert no_risk.expected_cost_musd == pytest.approx(no_hazard.expected_cost_musd, abs=1e-3)
    assert no_risk.nominations_mmcf == pytest.approx(no_hazard.nominations_mmcf, abs=1.0)
    assert list(no_risk.by_month["peaking_active"]) == list(no_hazard.by_month["peaking_active"])
    assert list(no_risk.maintenance["chosen_month"]) == list(no_hazard.maintenance["chosen_month"])
    assert no_risk.strategies.set_index("strategy").loc["optimised", "flood_risk_premium_musd"] == 0
    assert baseline.artifact("SupplyPlan").expected_cost_musd >= no_risk.expected_cost_musd


def test_likely_enough_surges_on_low_lying_peaking_plants_drop_a_peaking_contract(baseline):
    """What if both LNG plants stood on the estuary's low ground? Only LNG-A does in this territory, and
    losing it alone leaves enough peaking to be worth its standby fee."""
    def contracted_months(scale: float) -> int:
        flood = _flood_risk(baseline, scale)
        flooded_states = tuple(
            state if state.surge_m == 0 else replace(state, frame=state.frame.assign(
                max_depth_m=state.frame["asset_id"].map({"LNG-A": 1.5, "LNG-B": 1.5}).fillna(0.0)
            ))
            for state in flood.surge_states
        )
        capacity = _capacity_from(baseline, replace(flood, surge_states=flooded_states))
        return int(_plan_with(baseline, capacity=capacity).by_month["peaking_active"].sum())

    assert contracted_months(7.0) < contracted_months(0.0)


def test_the_filed_pipeline_capacity_is_the_one_the_plan_obeys(baseline):
    filed = baseline.artifact("SupplyTerms")["pipeline_capacity_mmcf"]
    capacity = baseline.artifact("Capacity")
    plan = baseline.artifact("SupplyPlan")
    before_overhauls = filed * capacity.pipeline
    planned = plan.by_month["pipeline_cap_mmcf"].to_numpy()
    assert (planned <= before_overhauls + 1e-6).all()
    assert (plan.nominations_mmcf <= planned + 1e-6).all()
    # What the plan has less than that is each overhaul's share of the pipeline for its days, once.
    days = np.array([monthrange(m.year, m.month)[1] for m in plan.months])
    share_days_taken = ((before_overhauls - planned) / filed * days).sum()
    jobs = capacity.maintenance
    assert share_days_taken == pytest.approx((jobs["share"] * jobs["duration_days"]).sum())


def _expected_cost(plan: SupplyPlan, strategy: str) -> float:
    return float(plan.strategies.set_index("strategy").loc[strategy, "expected_cost_musd"])


def test_the_plan_moves_a_winter_overhaul_to_a_cheaper_month_instead_of_keeping_the_usual_date(baseline):
    plan = baseline.artifact("SupplyPlan")
    schedule = plan.maintenance
    winter = {12, 1, 2, 3}
    due_in_winter = schedule[[m.month in winter for m in schedule["rule_month"]]]
    moved_out = due_in_winter[[m.month not in winter for m in due_in_winter["chosen_month"]]]
    assert not moved_out.empty
    assert (schedule["earliest_month"] <= schedule["chosen_month"]).all()
    assert (schedule["chosen_month"] <= schedule["latest_month"]).all()
    for strategy, fixed_dates in (
        ("optimised", "optimised_fixed_maintenance"),
        ("optimised_out_of_sample", "optimised_fixed_maintenance_out_of_sample"),
    ):
        assert _expected_cost(plan, strategy) < _expected_cost(plan, fixed_dates)


def test_a_turbine_closer_to_failure_has_its_overhaul_brought_forward(baseline):
    plan = baseline.artifact("SupplyPlan")
    health = baseline.artifact("AssetHealth")
    latest_job = plan.maintenance.sort_values("chosen_month").iloc[-1]
    worn = health.frame.copy()
    worn.loc[worn["asset_id"] == latest_job["asset_id"], "predicted_rul_cycles"] = 20.0  # 80 days
    capacity = baseline.rerun(
        "assets.capacity",
        health=replace(health, frame=worn), findings=baseline.artifact("InspectionFindings"),
        flood=baseline.artifact("FloodImpact"),
    )["capacity"]

    sooner = _plan_with(baseline, capacity=capacity).maintenance.set_index("asset_id")

    moved = sooner.loc[latest_job["asset_id"]]
    assert moved["latest_month"] < latest_job["chosen_month"]
    assert moved["chosen_month"] <= moved["latest_month"]


@pytest.mark.slow
def test_graph_variables_reach_the_decision_end_to_end(baseline):
    stormy = run_pipeline(
        baseline.settings, DECISION_CYCLE, {"storm_surge_m": "3.0", "uptake_scale": "0"}, warehouse=baseline.warehouse
    )
    assert stormy.result.status == "ok"
    assert stormy.run.latest("SupplyPlan").expected_cost_musd > baseline.artifact("SupplyPlan").expected_cost_musd
