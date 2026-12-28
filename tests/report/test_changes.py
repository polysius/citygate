"""The "what changed since the previous run" section, on small runs whose differences are known."""

from __future__ import annotations

import dataclasses

from citygate.core.contracts import SupplyPlan
from citygate.core.run import RunContext
from citygate.report import BriefContext, render_brief
from citygate.report.inputs import read_previous_run
from tests.report.builders import MONTHS, make_artifacts, make_plan
from tests.report.claim_checks import assert_claims_hold
from tests.report.conftest import VARIABLES, save_all
from tests.report.test_brief import parse, section_text


def changed_plan() -> SupplyPlan:
    """The fixture plan with one month's nomination up, peaking moved from Jan to Jul and one overhaul moved."""
    plan = make_plan(optimised_cost=121.0, served=0.985)
    by_month = plan.by_month.copy()
    by_month.loc[2, "nomination_mmcf"] += 300.0
    # Less than 1% and less than 100 MMcf, so not a move.
    by_month.loc[3, "nomination_mmcf"] += 5.0
    by_month.loc[2, "peaking_active"] = False
    by_month.loc[8, "peaking_active"] = True
    by_month["mean_demand_mmcf"] += 50.0
    maintenance = plan.maintenance.copy()
    maintenance.loc[0, "chosen_month"] = MONTHS[2]
    return dataclasses.replace(plan, by_month=by_month, maintenance=maintenance)


def start_run(first: RunContext, run_id: str, plan: SupplyPlan, variables: dict) -> tuple[RunContext, object]:
    run = RunContext(first.settings, first.warehouse, run_id=run_id, graph_name=first.graph_name, variables=variables)
    run.start()
    artifacts = make_artifacts(plan=plan)
    save_all(run, artifacts)
    return run, artifacts


def render(run: RunContext, artifacts, brief_context: BriefContext):
    context = dataclasses.replace(
        brief_context, run_id=run.run_id, variables=run.variables,
        previous_run=read_previous_run(run.warehouse, run.run_id, run.graph_name),
    )
    html, claims = render_brief(artifacts, context)
    assert_claims_hold(run.warehouse, claims)
    return section_text(parse(html), "since-previous"), claims


def test_the_first_run_says_there_is_nothing_to_compare_with(run, artifacts, brief_context):
    text, _ = render(run, artifacts, brief_context)
    assert text == "No earlier run of this graph in the warehouse has a plan to compare with."


def test_the_section_shows_what_moved_and_every_figure_holds(run, artifacts, brief_context):
    second, built = start_run(run, "run-2", changed_plan(), {**VARIABLES, "uptake_scale": 2.0})

    text, claims = render(second, built, brief_context)

    assert "compared with run run-1" in text
    assert "moved by more than 1% or 100 MMcf: 1. Overhauls that moved month: 1." in text
    assert "differ in these settings: uptake_scale." in text
    assert "added: Jul 2027; dropped: Jan 2027" in text
    assert "Overhaul of CS-A-2 Nov 2026 Jan 2027 moved" in text
    assert "Expected demand over the plan year, MMcf 31,200 31,800 +600" in text
    assert "Setting uptake_scale 1.25 2.0 changed" in text
    assert "Setting storm_surge_m" not in text
    assert any("run-1" in sql and "run-2" in sql for sql in claims["sql"])


def test_an_identical_rerun_reports_no_moves(run, artifacts, brief_context):
    second, built = start_run(run, "run-2", make_plan(), dict(VARIABLES))

    text, _ = render(second, built, brief_context)

    assert "or 100 MMcf: 0. Overhauls that moved month: 0. Both runs recorded the same settings." in text
    assert "added: none; dropped: none" in text


def test_a_shifted_plan_year_is_said_out_loud(run, artifacts, brief_context):
    plan = make_plan()
    by_month = plan.by_month.assign(month=[*MONTHS[1:], MONTHS[0].replace(year=MONTHS[0].year + 1)])
    second, built = start_run(run, "run-2", dataclasses.replace(plan, by_month=by_month), dict(VARIABLES))

    text, _ = render(second, built, brief_context)

    assert "The previous run planned Nov 2026 to Oct 2027." in text


def test_the_previous_run_is_the_latest_earlier_one_of_this_graph_with_a_plan(run, artifacts, brief_context):
    other_graph = RunContext(run.settings, run.warehouse, run_id="other", graph_name="summer")
    other_graph.start()
    save_all(other_graph, make_artifacts())
    RunContext(run.settings, run.warehouse, run_id="no-plan", graph_name=run.graph_name).start()
    current, _ = start_run(run, "run-2", make_plan(), {})
    start_run(run, "later", make_plan(), {})

    previous = read_previous_run(run.warehouse, current.run_id, current.graph_name)

    assert previous is not None and previous.run_id == "run-1"
