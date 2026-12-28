"""The optimised plan month by month: what a supply planner books, contracts and schedules."""

from __future__ import annotations

from citygate.report.evidence import ClaimBook, Scope, sql_literal
from citygate.report.fmt import joined, month_key, month_label, table, unbroken
from citygate.report.inputs import BriefArtifacts, BriefContext
from citygate.report.sections_plan import PEAKING_CONTRACTED

PLAN_TABLE = "art_supply_plan"
SCHEDULE_TABLE = "art_maintenance_schedule"

# The flows the plan expects once the weather is known: the column, its table header and what a claim calls it.
EXPECTED_FLOWS = (
    ("expected_storage_withdrawn_mmcf", "From storage (MMcf)", "Expected storage withdrawal"),
    ("expected_storage_injected_mmcf", "Into storage (MMcf)", "Expected storage injection"),
    ("expected_peaking_mmcf", "Peaking gas (MMcf)", "Expected peaking gas use"),
    ("expected_unserved_mmcf", "Unserved (MMcf)", "Expected unserved gas"),
)


def _cite_month_figure(
    scope: Scope, book: ClaimBook, column: str, month: object, value: float, what: str,
) -> str:
    key = month_key(month)
    return book.cite_artifact(
        scope, f"{value:,.0f}", value=value, text=f"{what} in {month_label(month)}, in MMcf: {value:.2f}",
        sql=scope.select(f"max({column})", PLAN_TABLE, f"substr(CAST(month AS VARCHAR), 1, 7) = {sql_literal(key)}"),
    )


def _cite_year_total(
    scope: Scope, book: ClaimBook, column: str, total: float, what: str,
) -> str:
    return book.cite_artifact(
        scope, f"{total:,.0f}", value=total, recomputes=True, text=f"{what} over the plan year, in MMcf: {total:.2f}",
        sql=scope.select(f"sum({column})", PLAN_TABLE),
    )


def _overhauls_by_month(schedule) -> dict[str, list[str]]:
    starting: dict[str, list[str]] = {}
    for job in schedule.sort_values("asset_id").itertuples():
        starting.setdefault(month_key(job.chosen_month), []).append(str(job.asset_id))
    return starting


def _month_table(arts: BriefArtifacts, scope: Scope, book: ClaimBook) -> str:
    by_month, schedule = arts.plan.by_month, arts.plan.maintenance
    starting = _overhauls_by_month(schedule)
    rows = []
    for month in by_month.itertuples():
        assets = starting.get(month_key(month.month), [])
        rows.append([
            month_label(month.month),
            _cite_month_figure(
                scope, book, "nomination_mmcf", month.month, float(month.nomination_mmcf),
                "Pipeline nomination of the optimised plan",
            ),
            "Yes" if float(month.peaking_active) > 0 else "No",
            joined([unbroken(asset) for asset in assets]) or "None",
            _cite_month_figure(
                scope, book, "mean_demand_mmcf", month.month, float(month.mean_demand_mmcf), "Expected demand",
            ),
        ])

    nominated = _cite_year_total(
        scope, book, "nomination_mmcf", float(by_month["nomination_mmcf"].sum()),
        "Pipeline nominations of the optimised plan",
    )
    peaking_months = int((by_month["peaking_active"].astype(float) > 0).sum())
    peaking = book.cite_artifact(
        scope, str(peaking_months), value=peaking_months, recomputes=True,
        text=f"Months that rely on peaking gas: {peaking_months}",
        sql=scope.select("count(*)", PLAN_TABLE, PEAKING_CONTRACTED),
    )
    overhauls = "None"
    if not schedule.empty:
        overhauls = book.cite_artifact(
            scope, str(len(schedule)), value=len(schedule), recomputes=True,
            text=f"Turbine overhauls the plan schedules: {len(schedule)}",
            sql=scope.select("count(*)", SCHEDULE_TABLE),
        )
    demand = _cite_year_total(
        scope, book, "mean_demand_mmcf", float(by_month["mean_demand_mmcf"].sum()), "Expected demand",
    )
    rows.append([
        "<strong>Total for the year</strong>",
        nominated,
        f"{peaking} {'month' if peaking_months == 1 else 'months'}",
        overhauls,
        demand,
    ])
    return table(
        "The optimised plan month by month",
        ["Month", "Pipeline nomination (MMcf)", "Peaking contracted", "Overhaul starts", "Expected demand (MMcf)"],
        rows, numeric=frozenset({1, 4}),
    )


def _flows_table(arts: BriefArtifacts, scope: Scope, book: ClaimBook) -> str:
    """Only the totals are cited: citing every month would add 48 claims to the appendix."""
    by_month = arts.plan.by_month
    rows = [
        # round() before formatting, so that solver noise just below zero does not print as "-0".
        [month_label(month["month"]), *(f"{round(month[column]):,}" for column, _, _ in EXPECTED_FLOWS)]
        for month in by_month.to_dict("records")
    ]
    totals = [
        _cite_year_total(scope, book, column, float(by_month[column].sum()), what)
        for column, _, what in EXPECTED_FLOWS
    ]
    rows.append(["<strong>Total for the year</strong>", *totals])
    return table(
        "Storage, peaking gas and unserved demand the optimised plan expects month by month",
        ["Month", *(header for _, header, _ in EXPECTED_FLOWS)],
        rows, numeric=frozenset(range(1, len(EXPECTED_FLOWS) + 1)),
    )


def monthly_plan_section(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    """Belongs to the section on the two plans, so it opens with a subheading."""
    scope = Scope(ctx.run_id, arts.plan)
    month_table = _month_table(arts, scope, book)
    flows_table = _flows_table(arts, scope, book)
    return f"""<h3 id="monthly-plan">The plan month by month</h3>
<p>These are the optimised plan's figures. An overhaul is listed in the month it starts.</p>
{month_table}
<p>A planner would order each month's pipeline gas, contract peaking and book the overhauls from this table,
and those are commitments made before the weather is known, while the expected figures average over the weather
years.</p>
<p>A month's nomination can exceed its expected demand. The pipeline contract has a minimum take that is paid
for whether or not it is used, and gas bought beyond a month's demand is injected into storage or resold.</p>
<p>Each nomination, demand figure and total is cited. The monthly peaking and overhaul entries are not cited
one by one.</p>
<p>The next table is what the plan expects to happen once the weather is known. These are not commitments. Each
figure is an average over the weather years the plan was fitted to, weighted over any storm surges it weighs.</p>
{flows_table}
<p>The totals are cited and the monthly figures are not cited one by one. The plan chooses each month's flows
knowing the whole weather year. Where two choices cost the same the solver picks one, so a single month's figure
can be less firm than the total for the year.</p>"""
