"""What changed since the previous run: the plan, and the inputs a planner would check first.

The section puts two runs side by side. It does not say which input moved which part of the plan, because
one pair of runs cannot show that.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from citygate.decision.planning import OPTIMISED_OUT_OF_SAMPLE
from citygate.report.evidence import SQL, ClaimBook, change_select, esc, run_select, sql_literal
from citygate.report.fmt import joined, month_key, month_label, musd, plain, table
from citygate.report.inputs import (
    MOVED_FRACTION,
    MOVED_MMCF,
    BriefArtifacts,
    BriefContext,
    PlanSnapshot,
    changed_settings,
    cost_strategy,
    expected_cost_musd,
    lowest_served_fraction,
    moved_months,
    overhaul_changes,
    overhaul_months,
    peaking_changes,
    previous_run_sql,
    setting_text,
    stored_figure,
)
from citygate.report.sections_plan import service

HEADING = '<h2 id="since-previous">What changed since the previous run</h2>'
NOT_SCHEDULED = "not in the schedule"
# A figure one of the two runs did not write. It carries no claim.
NOT_STORED = "not stored"
NO_PREVIOUS_RUN = "No earlier run of this graph in the warehouse finished ok with a plan to compare with."
# What a run that did not set a variable used.
DEFAULT_SETTING = "default"


@dataclass(frozen=True)
class _Comparison:
    """The two runs, and the means to cite a figure from either of them or from both."""

    previous: PlanSnapshot
    current: PlanSnapshot
    book: ClaimBook

    def cite(self, shown: str, value: float | str, sql: str, text: str, *, recomputes: bool = True) -> str:
        return self.book.cite(
            shown, text=text, value=value, kind=SQL, ref=f"runs:{self.previous.run_id}, {self.current.run_id}",
            sql=sql, label="two runs", recomputes=recomputes,
        )

    def row(
        self, name: str, expression: str, table_name: str, *conditions: str,
        before: float | None, after: float | None,
        show: Callable[[float], str], show_change: Callable[[float], str],
    ) -> list[str]:
        """One figure in the previous run, in this run, and the difference. ``name`` is plain text."""
        cells = [
            NOT_STORED if value is None else self.cite(
                show(value), value, run_select(run.run_id, expression, table_name, *conditions),
                f"{name}, {which}: {value:.4f}",
            )
            for run, value, which in ((self.previous, before, "previous run"), (self.current, after, "this run"))
        ]
        if before is None or after is None:
            return [esc(name), *cells, NOT_STORED]
        change = after - before
        sql = change_select(self.previous.run_id, self.current.run_id, expression, table_name, *conditions)
        cells.append(self.cite(show_change(change), change, sql, f"{name}, change between the runs: {change:.4f}"))
        return [esc(name), *cells]


def since_previous_section(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    previous = ctx.previous_run
    if previous is None:
        return f"{HEADING}\n<p>{NO_PREVIOUS_RUN}</p>"
    plan = arts.plan
    current = PlanSnapshot(
        ctx.run_id, ctx.variables, plan.by_month, plan.maintenance, plan.strategy_outcomes, plan.surge_outcomes,
    )
    runs = _Comparison(previous, current, book)
    run_cited = runs.cite(
        previous.run_id, previous.run_id, previous_run_sql(ctx.run_id, ctx.graph_name),
        f"The latest earlier run of this graph that finished ok and wrote a plan: {previous.run_id}",
    )

    # Built in page order so claim numbers read top to bottom.
    summary = _summary(runs)
    plan_table = table(
        "How the plan changed", ["Plan", "Previous run", "This run", "Change"],
        [*_cost_and_service_rows(runs), *_peaking_rows(runs), *_nomination_rows(runs), *_overhaul_rows(runs)],
        numeric=frozenset({1, 2, 3}),
    )
    input_table = table(
        "How the inputs changed", ["Input", "Previous run", "This run", "Change"],
        [*_demand_and_price_rows(runs), *_setting_rows(runs)], numeric=frozenset({1, 2, 3}),
    )
    return f"""{HEADING}
<p>This run is compared with run {run_cited}, the latest earlier run of this graph that finished ok and wrote a plan.
{summary}</p>
<h3>The plan</h3>
{plan_table}
<h3>The inputs</h3>
{input_table}"""


# --- the sentences ----------------------------------------------------------------------------------


def _summary(runs: _Comparison) -> str:
    months = _cite_moved_month_count(runs)
    overhauls = _cite_moved_overhaul_count(runs)
    settings = changed_settings(runs.previous, runs.current)
    if settings:
        inputs = f"The runs differ in these settings: {joined([f'<code>{esc(name)}</code>' for name in settings])}."
    else:
        inputs = "Both runs recorded the same settings."
    return (
        f"Months whose pipeline nomination moved by more than {MOVED_FRACTION:.0%} or {plain(MOVED_MMCF)} MMcf: "
        f"{months}. Overhauls that moved month: {overhauls}. {inputs}{_different_plan_years(runs)} The tables show "
        "what moved and do not say which input moved which part of the plan."
    )


def _different_plan_years(runs: _Comparison) -> str:
    """A warning for the reader when the runs plan different months, and nothing when they plan the same."""
    before, after = (list(run.by_month["month"].map(month_key)) for run in (runs.previous, runs.current))
    if before == after:
        return ""
    first, last = (month_label(f"{month}-01") for month in (before[0], before[-1]))
    return (
        f" The previous run planned {first} to {last}. Months are compared only where both runs plan them, and "
        "the demand totals cover different months."
    )


def _on_shared_months(runs: _Comparison, *conditions: str) -> str:
    """The FROM and WHERE that pair each plan month of this run with the same month of the previous one."""
    where = "\n  AND ".join((
        f"cur.run_id = {sql_literal(runs.current.run_id)}",
        f"prev.run_id = {sql_literal(runs.previous.run_id)}",
        *conditions,
    ))
    return f"FROM art_supply_plan AS cur\nJOIN art_supply_plan AS prev ON prev.month = cur.month\nWHERE {where}"


def _cite_moved_month_count(runs: _Comparison) -> str:
    count = len(moved_months(runs.previous, runs.current))
    difference = "abs(cur.nomination_mmcf - prev.nomination_mmcf)"
    moved = (
        f"({difference} > {MOVED_MMCF}\n       OR {difference} > {MOVED_FRACTION} * prev.nomination_mmcf)"
    )
    return runs.cite(
        str(count), count, f"SELECT count(*) AS value\n{_on_shared_months(runs, moved)}",
        f"Months whose nomination moved between the runs: {count}",
    )


def _cite_moved_overhaul_count(runs: _Comparison) -> str:
    before, after = overhaul_months(runs.previous), overhaul_months(runs.current)
    count = sum(before[asset] != after[asset] for asset in before.keys() & after.keys())
    sql = (
        "SELECT count(*) AS value\nFROM art_maintenance_schedule AS cur\n"
        "JOIN art_maintenance_schedule AS prev ON prev.asset_id = cur.asset_id\n"
        f"WHERE cur.run_id = {sql_literal(runs.current.run_id)}\n"
        f"  AND prev.run_id = {sql_literal(runs.previous.run_id)}\n"
        "  AND cur.chosen_month <> prev.chosen_month"
    )
    return runs.cite(str(count), count, sql, f"Overhauls that start in a different month in this run: {count}")


# --- the plan table ---------------------------------------------------------------------------------


def signed(value: float, digits: int) -> str:
    """A change with its sign. One that rounds to nothing shows as 0."""
    if round(value, digits) == 0:
        return "0"
    return f"{value:+,.{digits}f}"


def signed_musd(value: float) -> str:
    if round(value, 2) == 0:
        return musd(0.0)
    return ("+" if value > 0 else "-") + musd(abs(value))


def _cost_and_service_rows(runs: _Comparison) -> list[list[str]]:
    rows = []
    strategy = cost_strategy(runs.previous, runs.current)
    held_out = strategy == OPTIMISED_OUT_OF_SAMPLE
    before, after = (expected_cost_musd(run, strategy) for run in (runs.previous, runs.current))
    rows.append(runs.row(
        f"Expected cost, {'held out weather years' if held_out else 'in sample'}",
        "avg(total_cost_musd)", "art_plan_strategy_outcomes", f"strategy = {sql_literal(strategy)}",
        before=before, after=after, show=musd, show_change=signed_musd,
    ))
    before, after = (lowest_served_fraction(run) for run in (runs.previous, runs.current))
    rows.append(runs.row(
        "Lowest served fraction in any fitted weather year and surge",
        "min(served_fraction)", "art_plan_surge_outcomes",
        before=before, after=after, show=service,
        show_change=lambda change: f"{signed(change * 100, 2)} points",
    ))
    return rows


def _peaking_rows(runs: _Comparison) -> list[list[str]]:
    counts = []
    for run, which in ((runs.previous, "previous run"), (runs.current, "this run")):
        count = int(run.by_month["peaking_active"].astype(bool).sum())
        counts.append(runs.cite(
            str(count), count, run_select(run.run_id, "count(*)", "art_supply_plan", "peaking_active"),
            f"Months with a peaking contract, {which}: {count}",
        ))
    added, dropped = peaking_changes(runs.previous, runs.current)
    changes = [
        _cite_peaking_change(runs, "added", added, "cur", "prev"),
        _cite_peaking_change(runs, "dropped", dropped, "prev", "cur"),
    ]
    return [["Months with peaking gas", *counts, "; ".join(changes)]]


def _cite_peaking_change(runs: _Comparison, verb: str, months: list[str], with_it: str, without: str) -> str:
    where = _on_shared_months(runs, f"{with_it}.peaking_active", f"NOT {without}.peaking_active")
    if not months:
        sql = f"SELECT count(*) AS value\n{where}"
        return f"{verb}: {runs.cite('none', 0, sql, f'Peaking months {verb}: 0')}"
    listed = ", ".join(months)
    sql = f"SELECT string_agg(substr(CAST(cur.month AS VARCHAR), 1, 7), ', ' ORDER BY cur.month) AS value\n{where}"
    shown = ", ".join(month_label(f"{month}-01") for month in months)
    return f"{verb}: {runs.cite(shown, listed, sql, f'Peaking months {verb}: {listed}')}"


def _nomination_rows(runs: _Comparison) -> list[list[str]]:
    return [
        runs.row(
            f"Pipeline nomination, {month_label(f'{month.key}-01')}, MMcf",
            "max(nomination_mmcf)", "art_supply_plan",
            f"substr(CAST(month AS VARCHAR), 1, 7) = {sql_literal(month.key)}",
            before=float(month.nomination_mmcf_prev), after=float(month.nomination_mmcf_cur),
            show=lambda v: f"{v:,.0f}", show_change=lambda v: signed(v, 0),
        )
        for month in moved_months(runs.previous, runs.current).itertuples()
    ]


def _overhaul_rows(runs: _Comparison) -> list[list[str]]:
    """The overhauls that start in another month, or are scheduled by only one of the two runs."""
    rows = []
    for asset, before, after in overhaul_changes(runs.previous, runs.current):
        cells = [
            NOT_SCHEDULED if month is None else _cite_overhaul_month(runs, run, asset, month)
            for run, month in ((runs.previous, before), (runs.current, after))
        ]
        change = "in one run only" if before is None or after is None else "moved"
        rows.append([f"Overhaul of {esc(asset)}", *cells, change])
    return rows


def _cite_overhaul_month(runs: _Comparison, run: PlanSnapshot, asset: str, month: str) -> str:
    sql = run_select(
        run.run_id, "substr(CAST(max(chosen_month) AS VARCHAR), 1, 7)", "art_maintenance_schedule",
        f"asset_id = {sql_literal(asset)}",
    )
    return runs.cite(month_label(f"{month}-01"), month, sql, f"{asset}: overhaul month in run {run.run_id}: {month}")


# --- the input table --------------------------------------------------------------------------------


def _demand_and_price_rows(runs: _Comparison) -> list[list[str]]:
    demand = [stored_figure(run.by_month, "mean_demand_mmcf", "sum") for run in (runs.previous, runs.current)]
    price = [stored_figure(run.by_month, "citygate_price", "mean") for run in (runs.previous, runs.current)]
    return [
        runs.row(
            "Expected demand over the plan year, MMcf", "sum(mean_demand_mmcf)", "art_supply_plan",
            before=demand[0], after=demand[1],
            show=lambda v: f"{v:,.0f}", show_change=lambda v: signed(v, 0),
        ),
        runs.row(
            "Mean citygate price, $ per Mcf", "avg(citygate_price)", "art_supply_plan",
            before=price[0], after=price[1],
            show=lambda v: f"{v:,.2f}", show_change=lambda v: signed(v, 2),
        ),
    ]


def _setting_rows(runs: _Comparison) -> list[list[str]]:
    rows = []
    for name in changed_settings(runs.previous, runs.current):
        cells = []
        for run in (runs.previous, runs.current):
            if name not in run.variables:
                cells.append(DEFAULT_SETTING)
                continue
            text = setting_text(run.variables[name])
            path = sql_literal(f"$.{name}")
            sql = run_select(run.run_id, f"json_extract_string(variables_json, {path})", "runs")
            cells.append(runs.cite(text, text, sql, f"Setting {name} in run {run.run_id}: {text}", recomputes=False))
        rows.append([f"Setting <code>{esc(name)}</code>", *cells, "changed"])
    return rows
