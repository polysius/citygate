"""Turbine maintenance: the month the plan chose for each overhaul, and what choosing it is worth."""

from __future__ import annotations

import pandas as pd

from citygate.decision.planning import (
    OPTIMISED,
    OPTIMISED_FIXED_MAINTENANCE,
    OPTIMISED_FIXED_MAINTENANCE_OUT_OF_SAMPLE,
    OPTIMISED_OUT_OF_SAMPLE,
)
from citygate.report.evidence import ClaimBook, Scope, esc, sql_literal
from citygate.report.fmt import analysis, month_key, month_label, musd, table
from citygate.report.inputs import BriefArtifacts, BriefContext
from citygate.report.sections_plan import Comparison, cite_strategy_figure, cost_gap_sql, has_held_out, strategy_row

SCHEDULE_TABLE = "art_maintenance_schedule"
# The optimiser has no crew limit and no charge for an early overhaul (see OVERHAUL_TIE_BREAK_MUSD).
GROSS_SAVING_NOTE = (
    "The saving is gross: the plan assumes enough crews for any number of overhauls in a month, and it charges "
    "nothing for bringing an overhaul forward, though the next one then comes sooner too."
)
JOBS_TABLE = "art_maintenance_jobs"
# What a job column stands for, given the first plan month. Windows are stored as month indexes
# and the usual date as a day of the plan year.
FROM_JOB = {
    "earliest_month": ("{start} + to_months(CAST(max(earliest_month) AS INTEGER))", "%Y-%m"),
    "latest_month": ("{start} + to_months(CAST(max(latest_month) AS INTEGER))", "%Y-%m"),
    "rule_start_date": ("{start} + CAST(max(rule_start_day) AS INTEGER)", "%Y-%m-%d"),
}
SCHEDULE_COLUMNS = (
    ("earliest_month", "Earliest month"),
    ("latest_month", "Latest month"),
    ("rule_start_date", "Usual date"),
    ("chosen_month", "Chosen month"),
    ("kept_usual_date", "On the usual dates"),
)
# Differences smaller than this print as $0.00M.
NO_DIFFERENCE_MUSD = 0.005


def _date_label(day: object) -> str:
    stamp = pd.Timestamp(day)
    return f"{stamp.day} {stamp:%b %Y}"


def _cell(column: str, value: object) -> tuple[str, str]:
    """What the table shows for a schedule value, and what the claim's query answers."""
    if column == "kept_usual_date":
        answer = "yes" if value else "no"
        return answer, answer
    if column == "rule_start_date":
        return _date_label(value), pd.Timestamp(value).strftime("%Y-%m-%d")
    return month_label(value), month_key(value)


def _cell_sql(plan_scope: Scope, jobs_scope: Scope, asset_id: str, column: str) -> str:
    """Work a window or usual date out from the job; only the plan's own choice is read from the schedule."""
    asset = f"asset_id = {sql_literal(asset_id)}"
    if column == "kept_usual_date":
        kept = "CASE WHEN bool_and(kept_usual_date) THEN 'yes' ELSE 'no' END"
        return plan_scope.select(kept, SCHEDULE_TABLE, asset)
    if column not in FROM_JOB:
        return plan_scope.select(f"strftime(max({column}), '%Y-%m')", SCHEDULE_TABLE, asset)
    expression, date_format = FROM_JOB[column]
    first_month = jobs_scope.rows("CAST(min(month) AS DATE)", "art_capacity")
    day = expression.format(start=f"({first_month})")
    return jobs_scope.select(f"strftime({day}, '{date_format}')", JOBS_TABLE, asset)


def _cite_cell(
    book: ClaimBook, plan_scope: Scope, jobs_scope: Scope, asset_id: str, column: str, title: str, value: object,
) -> str:
    shown, answer = _cell(column, value)
    recomputes = column in FROM_JOB
    return book.cite_artifact(
        jobs_scope if recomputes else plan_scope, shown,
        text=f"{asset_id}: {title.lower()} of the overhaul: {answer}", value=answer,
        sql=_cell_sql(plan_scope, jobs_scope, asset_id, column), recomputes=recomputes,
    )


def _schedule_table(arts: BriefArtifacts, plan_scope: Scope, jobs_scope: Scope, book: ClaimBook) -> str:
    rows = [
        [
            esc(job["asset_id"]),
            *(
                _cite_cell(book, plan_scope, jobs_scope, str(job["asset_id"]), column, title, job[column])
                for column, title in SCHEDULE_COLUMNS
            ),
        ]
        for job in arts.plan.maintenance.to_dict("records")
    ]
    return table(["Asset", *(title for _, title in SCHEDULE_COLUMNS)], rows)


def _moved_sentence(arts: BriefArtifacts, scope: Scope, book: ClaimBook) -> str:
    schedule = arts.plan.maintenance
    moved = int((~schedule["kept_usual_date"].astype(bool)).sum())
    moved_cited = book.cite_artifact(
        scope, str(moved), text=f"Overhauls moved off their usual dates: {moved}", value=moved,
        recomputes=True, sql=scope.select("count(*)", SCHEDULE_TABLE, "NOT kept_usual_date"),
    )
    total_cited = book.cite_artifact(
        scope, str(len(schedule)), text=f"Overhauls whose timing the plan could choose: {len(schedule)}",
        value=len(schedule), recomputes=True, sql=scope.select("count(*)", SCHEDULE_TABLE),
    )
    return (
        f"<p>The plan moves {moved_cited} of {total_cited} overhauls off the usual dates. "
        "Each may be done inside any month from the earliest to the latest shown, so a move can stay "
        "within the usual month.</p>"
    )


def _value_sentence(arts: BriefArtifacts, scope: Scope, book: ClaimBook, *, held_out: bool) -> str:
    """The optimised plan against the same optimisation with every overhaul kept on its usual date."""
    plan = arts.plan
    sample = "out of sample" if held_out else "in sample"
    names = (
        (OPTIMISED_OUT_OF_SAMPLE, OPTIMISED_FIXED_MAINTENANCE_OUT_OF_SAMPLE) if held_out
        else (OPTIMISED, OPTIMISED_FIXED_MAINTENANCE)
    )
    costs = [float(strategy_row(plan, name)["expected_cost_musd"]) for name in names]
    comparison = Comparison(*names, *costs)
    chosen_cited, usual_cited = (
        cite_strategy_figure(
            book, scope, musd(cost), strategy=name, column="expected_cost_musd", value=cost,
            text=f"Expected cost of the {title} {sample}, in $M: {cost:.2f}",
        )
        for name, cost, title in zip(
            names, costs, ("optimised plan", "plan with overhauls on their usual dates"), strict=True
        )
    )
    saving = comparison.saving
    saving_cited = book.cite_artifact(
        scope, musd(abs(saving)),
        text=f"Saving from choosing the overhaul months {sample}, in $M: {saving:.2f}", value=saving,
        sql=cost_gap_sql(scope, comparison), recomputes=True,
    )
    if abs(saving) < NO_DIFFERENCE_MUSD:
        difference = f"makes no difference to the expected cost (a gap of {saving_cited})"
    else:
        difference = f"costs {saving_cited} {'less' if saving > 0 else 'more'} than keeping the usual dates"
    return f"choosing the overhaul months {difference}: {chosen_cited} against {usual_cited}."


def maintenance_section(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    heading = '<h2 id="maintenance">Turbine maintenance</h2>'
    if arts.plan.maintenance.empty:
        return (
            f"{heading}\n<p>No overhaul could be moved in this run. An overhaul with no time to spare keeps its "
            "date and is counted in the capacity derates.</p>"
        )
    scope = Scope(ctx.run_id, arts.plan)
    held_out = has_held_out(arts.plan)
    opening = "On weather years held out from the fit," if held_out else "In sample,"
    headline = f"<p><strong>{opening} {_value_sentence(arts, scope, book, held_out=held_out)}</strong></p>"
    in_sample = ""
    if held_out:
        in_sample = (
            "<p>In sample, on the weather years the commitments were fitted to, "
            f"{_value_sentence(arts, scope, book, held_out=False)}</p>"
        )
    basis = (
        "The comparison holds everything else optimised, so the gap is the effect of the overhaul dates alone. "
        "The out-of-sample figure is the fairer one, since the months were not chosen on the years it is costed on. "
        + GROSS_SAVING_NOTE
    )
    return f"""{heading}
{headline}
{_moved_sentence(arts, scope, book)}
{_schedule_table(arts, scope, Scope(ctx.run_id, arts.capacity), book)}
{in_sample}
{analysis(basis if held_out else "The run stored no held-out weather years, so this figure is in sample only. "
         + GROSS_SAVING_NOTE)}"""
