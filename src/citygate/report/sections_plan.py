"""Sections 2, 3, 4 and 7: the decision, its assumptions, the requirement matrix and the candidate cards."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from citygate.report.evidence import DOCUMENT, SQL, ClaimBook, Scope, esc, sql_literal
from citygate.report.fmt import analysis, month_key, month_label, musd, percent, plain, table, tag
from citygate.report.inputs import BriefArtifacts, BriefContext

OPTIMISED = "optimised"
RULE_OF_THUMB = "rule_of_thumb"
STRATEGY_TITLES = {OPTIMISED: "Optimised plan", RULE_OF_THUMB: "Rule of thumb"}

SERVICE_TARGET = 0.98
# A served fraction within three points of the target is a partial pass.
SERVICE_PARTIAL = SERVICE_TARGET - 0.03

REQUIREMENTS: tuple[tuple[str, str], ...] = (
    ("R1", "Expected service at least 98 percent"),
    ("R2", "Service at least 98 percent in every weather year"),
    ("R3", "Expected cost no higher than the rule of thumb"),
)


@dataclass(frozen=True)
class Cell:
    verdict: str  # Y, P, N or unknown
    detail: str  # html, with its citation


def strategy_row(plan, name: str) -> pd.Series:
    rows = plan.strategies[plan.strategies["strategy"] == name]
    if rows.empty:
        raise ValueError(f"SupplyPlan.strategies has no {name!r} row; found {list(plan.strategies['strategy'])}")
    return rows.iloc[0]


# Each strategy figure is the mean of this column over the weather years, which only the optimised plan stores.
OUTCOME_COLUMN_OF = {"expected_cost_musd": "total_cost_musd", "served_fraction": "served_fraction"}


def _cite_strategy_figure(
    book: ClaimBook, scope: Scope, shown: str, *, strategy: str, column: str, text: str, value: float,
    verdict: str = "",
) -> str:
    """Recompute the optimised plan's figure from its outcomes; read the rule of thumb's as stored."""
    recomputes = strategy == OPTIMISED
    if recomputes:
        sql = scope.select(f"avg({OUTCOME_COLUMN_OF[column]})", "art_plan_outcomes")
    else:
        sql = scope.select(f"max({column})", "art_plan_strategies", f"strategy = {sql_literal(strategy)}")
    return book.cite_artifact(
        scope, shown, text=text, value=value, sql=sql, recomputes=recomputes, verdict=verdict,
    )


def _cost_gap_sql(scope: Scope, template: str) -> str:
    """SQL over both strategies' costs; ``template`` uses {rule} and {opt} for the two expected costs.

    The rule of thumb's cost is the stored figure; the optimised cost is computed from its outcomes.
    """
    rule = scope.rows(
        "max(expected_cost_musd)", "art_plan_strategies", f"strategy = {sql_literal(RULE_OF_THUMB)}"
    )
    optimised = scope.rows("avg(total_cost_musd)", "art_plan_outcomes")
    return f"SELECT {template.format(rule=f'({rule})', opt=f'({optimised})')} AS value"


def _peaking_months(plan) -> list[str]:
    by_month = plan.by_month
    active = by_month["peaking_active"].astype(float) > 0
    return [month_key(m) for m in by_month.loc[active, "month"]]


def _peaking_filter() -> str:
    return "CAST(peaking_active AS INTEGER) > 0"


def bottom_line(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    plan = arts.plan
    scope = Scope(ctx.run_id, plan)
    opt_cost = float(strategy_row(plan, OPTIMISED)["expected_cost_musd"])
    rule_cost = float(strategy_row(plan, RULE_OF_THUMB)["expected_cost_musd"])
    saving = rule_cost - opt_cost
    served = float(strategy_row(plan, OPTIMISED)["served_fraction"])

    opt_cited = _cite_strategy_figure(
        book, scope, musd(opt_cost), strategy=OPTIMISED, column="expected_cost_musd",
        text=f"Expected cost of the optimised plan, in $M: {opt_cost:.2f}", value=opt_cost,
    )
    rule_cited = _cite_strategy_figure(
        book, scope, musd(rule_cost), strategy=RULE_OF_THUMB, column="expected_cost_musd",
        text=f"Expected cost of the rule of thumb, in $M: {rule_cost:.2f}", value=rule_cost,
    )
    saving_cited = book.cite_artifact(
        scope, musd(abs(saving)), text=f"Saving of the optimised plan against the rule of thumb, in $M: {saving:.2f}",
        value=saving, sql=_cost_gap_sql(scope, "{rule} - {opt}"), recomputes=True,
    )
    direction = "less" if saving >= 0 else "more"
    percent_html = ""
    if rule_cost > 0:
        saving_percent = 100.0 * saving / rule_cost
        percent_html = " (" + book.cite_artifact(
            scope, f"{abs(saving_percent):.1f}%",
            text=f"Saving of the optimised plan against the rule of thumb, in percent: {saving_percent:.2f}",
            value=saving_percent, sql=_cost_gap_sql(scope, "100.0 * ({rule} - {opt}) / {rule}"), recomputes=True,
        ) + ")"
    served_cited = _cite_strategy_figure(
        book, scope, percent(served), strategy=OPTIMISED, column="served_fraction",
        text=f"Expected served fraction of the optimised plan: {served:.4f}", value=served,
    )

    months = _peaking_months(plan)
    count_cited = book.cite_artifact(
        scope, str(len(months)), text=f"Months that rely on peaking gas: {len(months)}", value=len(months),
        sql=scope.select("count(*)", "art_supply_plan", _peaking_filter()), recomputes=True,
    )
    if months:
        listed = ", ".join(month_label(f"{m}-01") for m in months)
        named_cited = book.cite_artifact(
            scope, listed, text=f"Months that rely on peaking gas: {', '.join(months)}", value=", ".join(months),
            sql=scope.select(
                "string_agg(substr(CAST(month AS VARCHAR), 1, 7), ', ' ORDER BY month)",
                "art_supply_plan", _peaking_filter(),
            ),
            recomputes=True,
        )
        peaking_html = f"{count_cited} of 12 months rely on peaking gas: {named_cited}."
    else:
        peaking_html = f"{count_cited} of 12 months rely on peaking gas."

    verdict_sentence = (
        "The optimised plan is expected to cost less than the rule of thumb, so the standby fee for peaking "
        "gas is covered across the weather scenarios."
        if saving > 0
        else "The optimised plan is not expected to cost less than the rule of thumb on these scenarios."
    )
    return f"""<h2 id="bottom-line">Bottom line</h2>
<div class="card">
<p><strong>The optimised plan is expected to cost {opt_cited}, {saving_cited}{percent_html} {direction} than
the rule of thumb at {rule_cited}.</strong></p>
<ul>
<li>Expected served fraction of demand under the optimised plan: {served_cited}.</li>
<li>{peaking_html}</li>
</ul>
{analysis(verdict_sentence)}
</div>"""


def _variable_item(name: str, value: object, ctx: BriefContext, book: ClaimBook) -> str:
    label = f"<code>{esc(name)}</code> = "
    path = sql_literal(f"$.{name}")
    sql_ref = f"runs:{ctx.run_id}"
    where = f"run_id = {sql_literal(ctx.run_id)}"
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        # Lists, mappings and booleans are shown as text; only plain numbers and strings are claims.
        return f"<li>{label}<code>{esc(json.dumps(value, default=str, sort_keys=True))}</code></li>"
    if isinstance(value, str):
        sql = f"SELECT json_extract_string(variables_json, {path}) AS value\nFROM runs\nWHERE {where}"
        shown = value
    else:
        sql = f"SELECT CAST(json_extract_string(variables_json, {path}) AS DOUBLE) AS value\nFROM runs\nWHERE {where}"
        shown = plain(float(value))
    cited = book.cite(
        shown, text=f"Variable {name} of this run: {value}", value=value if isinstance(value, str) else float(value),
        kind=SQL, ref=sql_ref, sql=sql, label="run",
    )
    return f"<li>{label}{cited}</li>"


def assumptions(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    terms = arts.terms
    scope = Scope(ctx.run_id, terms)
    rows = []
    for name in terms.TERM_NAMES:
        value = float(terms.values[name])
        sql = scope.select("max(value)", "art_supply_terms", f"term = {sql_literal(name)}")
        citation = terms.citations.get(name)
        text = f"Filed contract term {name}: {value}"
        if citation is None:
            cited = book.cite_artifact(scope, plain(value), text=text, value=value, sql=sql)
            filed = "no page recorded"
        else:
            ref = f"{citation.doc_id}:p{citation.page}"
            cited = book.cite(
                plain(value), text=f"{text} (document {citation.doc_id}, page {citation.page})", value=value,
                kind=DOCUMENT, ref=ref, sql=sql, label=f"{citation.doc_id} p.{citation.page}",
            )
            section = f", {citation.section}" if citation.section else ""
            filed = f"{esc(citation.doc_id)}, page {citation.page}{esc(section)}"
        rows.append([esc(name.replace("_", " ")), cited, filed])
    terms_table = table(["Term", "Filed value", "Filed in"], rows, numeric=frozenset({1}))

    if ctx.variables:
        items = "\n".join(_variable_item(n, v, ctx, book) for n, v in sorted(ctx.variables.items()))
        variables_html = f"<ul>\n{items}\n</ul>"
    else:
        variables_html = "<p>No variables were set for this run, so every node used its default.</p>"

    requirements = "\n".join(f"<li><strong>{code}</strong>: {esc(title)}.</li>" for code, title in REQUIREMENTS)
    return f"""<h2 id="assumptions">Assumptions and requirements</h2>
<h4>Filed contract terms</h4>
<p>Each value is cited to the page of the filed gas supply plan it was read from.</p>
{terms_table}
<h4>Variables of this run</h4>
{variables_html}
<h4>Requirements the strategies are held to</h4>
<ul>
{requirements}
</ul>"""


def _service_verdict(served: float) -> str:
    if served >= SERVICE_TARGET:
        return "Y"
    return "P" if served >= SERVICE_PARTIAL else "N"


def _worst_year_cell(plan, scope: Scope, book: ClaimBook) -> Cell:
    """The optimiser minimises expected cost, so nothing forces every weather year to be served."""
    if plan.outcomes.empty:
        return Cell("unknown", "no weather year outcomes are stored")
    worst = float(plan.outcomes["served_fraction"].min())
    verdict = _service_verdict(worst)
    return Cell(verdict, book.cite_artifact(
        scope, percent(worst), text=f"Optimised plan: served fraction in its worst weather year: {worst:.4f}",
        value=worst, recomputes=True, verdict=verdict,
        sql=scope.select("min(served_fraction)", "art_plan_outcomes"),
    ))


def evaluate_strategies(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> dict[str, list[Cell]]:
    """One cell per requirement for each strategy. Safe to call twice: repeated claims are the same claims."""
    plan = arts.plan
    scope = Scope(ctx.run_id, plan)
    cells: dict[str, list[Cell]] = {}
    for name in (OPTIMISED, RULE_OF_THUMB):
        title = STRATEGY_TITLES[name]
        served = float(strategy_row(plan, name)["served_fraction"])
        service = _service_verdict(served)
        service_cell = Cell(service, _cite_strategy_figure(
            book, scope, percent(served), strategy=name, column="served_fraction", value=served, verdict=service,
            text=f"{title}: expected served fraction {served:.4f} against the 98% requirement",
        ))
        cells[name] = [service_cell]

    cells[OPTIMISED].append(_worst_year_cell(plan, scope, book))
    cells[RULE_OF_THUMB].append(Cell("unknown", "outcomes per weather year are not stored for this strategy"))

    saving = (
        float(strategy_row(plan, RULE_OF_THUMB)["expected_cost_musd"])
        - float(strategy_row(plan, OPTIMISED)["expected_cost_musd"])
    )
    cost = "Y" if saving >= -1e-9 else "N"
    shown = f"{musd(abs(saving))} {'below' if saving >= 0 else 'above'}"
    cells[OPTIMISED].append(Cell(cost, book.cite_artifact(
        scope, shown, text=f"Optimised plan: expected cost below the rule of thumb by, in $M: {saving:.2f}",
        value=saving, recomputes=True, verdict=cost, sql=_cost_gap_sql(scope, "{rule} - {opt}"),
    )))
    cells[RULE_OF_THUMB].append(Cell("Y", "the reference strategy"))
    return cells


def requirement_matrix(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    cells = evaluate_strategies(arts, ctx, book)
    rows = []
    for index, (code, title) in enumerate(REQUIREMENTS):
        row = [f"<strong>{code}</strong> {esc(title)}"]
        for name in (OPTIMISED, RULE_OF_THUMB):
            cell = cells[name][index]
            row.append(f"{tag(cell.verdict)}<br>{cell.detail}")
        rows.append(row)
    matrix = table(["Requirement", *STRATEGY_TITLES.values()], rows, centered=frozenset({1, 2}))
    return f"""<h2 id="matrix">Requirement matrix</h2>
<p>{tag("Y")} means the requirement is met, {tag("P")} means within three points of the service target,
{tag("N")} means it is not met and {tag("unknown")} means the run did not store what is needed to check it.</p>
{matrix}"""



def _verdict_summary(cells: list[Cell]) -> str:
    verdicts = {c.verdict for c in cells}
    if "N" in verdicts:
        return "N"
    return "Y" if verdicts == {"Y"} else "P"


def candidates(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    plan = arts.plan
    scope = Scope(ctx.run_id, plan)
    cells = evaluate_strategies(arts, ctx, book)
    cards = []
    for name in (OPTIMISED, RULE_OF_THUMB):
        row = strategy_row(plan, name)
        cost = float(row["expected_cost_musd"])
        served = float(row["served_fraction"])
        meta = [
            "Expected cost: " + _cite_strategy_figure(
                book, scope, musd(cost), strategy=name, column="expected_cost_musd", value=cost,
                text=f"Expected cost of {STRATEGY_TITLES[name].lower()}, in $M: {cost:.2f}",
            ),
            "Expected served fraction: " + _cite_strategy_figure(
                book, scope, percent(served), strategy=name, column="served_fraction", value=served,
                text=f"Expected served fraction of {STRATEGY_TITLES[name].lower()}: {served:.4f}",
            ),
        ]
        if name == OPTIMISED and not plan.outcomes.empty:
            worst = float(plan.outcomes["total_cost_musd"].max())
            meta.append("Costliest weather year: " + book.cite_artifact(
                scope, musd(worst), text=f"Cost of the optimised plan in its costliest scenario, in $M: {worst:.2f}",
                value=worst, recomputes=True, sql=scope.select("max(total_cost_musd)", "art_plan_outcomes"),
            ))
        verdict = _verdict_summary(cells[name])
        failed = [code for (code, _), c in zip(REQUIREMENTS, cells[name], strict=True) if c.verdict == "N"]
        unknown = [code for (code, _), c in zip(REQUIREMENTS, cells[name], strict=True) if c.verdict == "unknown"]
        if verdict == "Y":
            summary = "Meets every requirement."
        elif verdict == "N":
            summary = f"Fails {', '.join(failed)}."
        else:
            summary = "Meets the requirements it was checked against" + (
                f"; {', '.join(unknown)} could not be checked." if unknown else " with a partial pass."
            )
        meta_html = "".join(f"<div>{item}</div>" for item in meta)
        cards.append(f"""<div class="card" id="strategy-{esc(name)}">
<h3>{esc(STRATEGY_TITLES[name])} {tag(verdict)}</h3>
<div class="meta">{meta_html}</div>
<div class="verdict"><strong>Verdict:</strong> {esc(summary)}</div>
</div>""")
    return '<h2 id="candidates">Candidates</h2>\n' + "\n".join(cards)
