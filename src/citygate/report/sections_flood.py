"""Flood risk: what weighing storm surges costs, how badly each surge could go, and what it changed."""

from __future__ import annotations

import pandas as pd

from citygate.core.contracts import EVERY_SITE
from citygate.decision.planning import (
    FLOOD_MOVE_TOLERANCE_MMCF,
    OPTIMISED,
    commitments_moved_by_flood,
    sites_by_value,
)
from citygate.report.evidence import ClaimBook, Scope, esc, sql_literal
from citygate.report.fmt import month_key, month_label, musd, percent, plain, table
from citygate.report.inputs import BriefArtifacts, BriefContext
from citygate.report.sections_plan import (
    SERVICE_TARGET,
    SURGE_OUTCOMES_TABLE,
    cite_lowest_year_served,
    service,
    strategy_row,
)

OUTCOMES_TABLE = SURGE_OUTCOMES_TABLE
PROTECTION_TABLE = "art_site_protection"
# A value below this would print as $0.00M.
NO_VALUE_MUSD = 0.005
# Served fractions closer than this are the same result reached by two solves.
SAME_SERVICE = 1e-9


def surge_label(surge_m: float) -> str:
    return "No surge" if surge_m == 0 else f"{plain(surge_m)} m surge"


def storm_is_certain(surges: pd.DataFrame) -> bool:
    """Whether the run set a storm as certain (``storm_surge_m``), so no assumed probability enters its figures."""
    heights = surges["surge_m"].unique()
    return len(heights) == 1 and heights[0] > 0


def _surge_table(surges: pd.DataFrame, scope: Scope, book: ClaimBook) -> str:
    rows = []
    for surge_m, states in surges.groupby("surge_m"):
        surge_m = float(surge_m)
        at_surge = f"surge_m = {surge_m!r}"
        probability = float(states["probability"].iloc[0])
        lowest = float(states["served_fraction"].min())
        probability_cited = book.cite_artifact(
            scope, percent(probability), value=probability,
            text=f"Probability of the {surge_label(surge_m).lower()} state: {probability:.4f}",
            sql=scope.select("max(probability)", OUTCOMES_TABLE, at_surge),
        )
        lowest_cited = book.cite_artifact(
            scope, service(lowest), value=lowest, recomputes=True,
            text=f"Lowest served fraction in any weather year, {surge_label(surge_m).lower()}: {lowest:.4f}",
            sql=scope.select("min(served_fraction)", OUTCOMES_TABLE, at_surge),
        )
        rows.append([esc(surge_label(surge_m)), probability_cited, lowest_cited])
    headers = ["Storm surge", "Probability", "Lowest share of demand served in any weather year"]
    return table(headers, rows, numeric=frozenset({1, 2}))


def _probability_note(surges: pd.DataFrame) -> str:
    if storm_is_certain(surges):
        return "This run set that storm as certain to happen."
    return (
        "The probabilities are assumptions of the twin, not measured. Unserved gas costs the filed penalty only, "
        "and repair costs and safety are left out, so on those counts the premium understates what flood risk "
        "costs. Until the storm month the plan adjusts in the same way whether or not the storm will come. It "
        "still sees each weather year's demand in advance, which could bias the premium either way."
    )


def _worst_case_sentence(surges: pd.DataFrame, scope: Scope, book: ClaimBook) -> str:
    lowest = float(surges["served_fraction"].min())
    lowest_cited = book.cite_artifact(
        scope, service(lowest), value=lowest, recomputes=True,
        text=f"Lowest served fraction in any weather year and surge state: {lowest:.4f}",
        sql=scope.select("min(served_fraction)", OUTCOMES_TABLE),
    )
    if lowest >= 1 - SAME_SERVICE:
        return f"Every weather year is served in full under every surge state: the lowest is {lowest_cited}."

    worst = surges[surges["served_fraction"] <= lowest + SAME_SERVICE]
    at_lowest = (
        f"served_fraction <= ({scope.rows('min(served_fraction)', OUTCOMES_TABLE)}) + {SAME_SERVICE!r}"
    )

    def cite_where(column: str, shown: str, values: list, what: str) -> str:
        listed = ", ".join(str(value) for value in values)
        return book.cite_artifact(
            scope, shown, value=listed, recomputes=True, text=f"{what} with the lowest served fraction: {listed}",
            sql=scope.select(
                f"string_agg(DISTINCT CAST({column} AS VARCHAR), ', ' ORDER BY CAST({column} AS VARCHAR))",
                OUTCOMES_TABLE, at_lowest,
            ),
        )

    years = sorted(int(year) for year in worst["weather_year"].unique())
    year_cited = cite_where("weather_year", ", ".join(str(y) for y in years), years, "Weather years")
    surge_heights = sorted(float(surge) for surge in worst["surge_m"].unique())
    if len(surge_heights) == surges["surge_m"].nunique() > 1:
        where = "under every surge state alike"
    else:
        # Several states can tie for the lowest; each one alone gives that service, so they read as "or".
        labels = " or ".join(f"a {surge_label(s)}" if s else "no surge" for s in surge_heights)
        either = "either " if len(surge_heights) > 1 else ""
        where = f"with {either}" + cite_where("surge_m", labels, surge_heights, "Surge heights in metres")
    year_word = "weather years" if len(years) > 1 else "weather year"
    return f"The lowest single case serves {lowest_cited} of demand, in {year_word} {year_cited} {where}."


def _moved_count_sql(scope: Scope) -> str:
    """Count every commitment that differs from the one in the plan fitted with no storm possible."""
    counts = (
        scope.rows(
            "count(*)", "art_supply_plan",
            f"abs(nomination_mmcf - nomination_without_flood_mmcf) > {FLOOD_MOVE_TOLERANCE_MMCF}",
        ),
        scope.rows(
            "count(*)", "art_supply_plan",
            "CAST(peaking_active AS INTEGER) <> CAST(peaking_active_without_flood AS INTEGER)",
        ),
        scope.rows(
            "count(*)", "art_maintenance_schedule",
            "(chosen_month <> chosen_month_without_flood OR kept_usual_date <> kept_usual_date_without_flood)",
        ),
    )
    return "SELECT " + " + ".join(f"({count})" for count in counts) + " AS value"


def _commitment_sentence(arts: BriefArtifacts, scope: Scope, book: ClaimBook) -> str:
    moved = commitments_moved_by_flood(arts.plan.by_month, arts.plan.maintenance)
    count_cited = book.cite_artifact(
        scope, str(moved.count), value=moved.count, recomputes=True,
        text=f"Commitments of the optimised plan that flood risk changed: {moved.count}",
        sql=_moved_count_sql(scope),
    )
    compared = "against the plan fitted with no storm possible"
    if not moved.count:
        return (
            f"Flood risk changed {count_cited} commitments of the optimised plan: no pipeline nomination, "
            f"peaking contract or overhaul timing differs {compared}."
        )

    def month_list(months: tuple, what: str) -> str:
        keys = ", ".join(month_key(m) for m in months)
        differs = (
            f"abs(nomination_mmcf - nomination_without_flood_mmcf) > {FLOOD_MOVE_TOLERANCE_MMCF}"
            if what == "pipeline nominations"
            else "CAST(peaking_active AS INTEGER) <> CAST(peaking_active_without_flood AS INTEGER)"
        )
        cited = book.cite_artifact(
            scope, ", ".join(month_label(m) for m in months), value=keys, recomputes=True,
            text=f"Months whose {what} flood risk changed: {keys}",
            sql=scope.select(
                "string_agg(substr(CAST(month AS VARCHAR), 1, 7), ', ' ORDER BY month)", "art_supply_plan", differs,
            ),
        )
        return f"{what} in {cited}"

    parts = []
    if moved.nomination_months:
        parts.append(month_list(moved.nomination_months, "pipeline nominations"))
    if moved.peaking_months:
        parts.append(month_list(moved.peaking_months, "peaking contracts"))
    for asset_id in moved.overhauls:
        parts.append(f"the timing of the {esc(asset_id)} overhaul")
    return f"Flood risk changed {count_cited} commitments of the optimised plan {compared}: {'; '.join(parts)}."


def _protection_sentence(
    site_protection: pd.DataFrame, storm_certain: bool, scope: Scope, book: ClaimBook
) -> str:
    """Which site is most worth protecting from flood, and whether that would be enough for R2."""
    sites = sites_by_value(site_protection)
    if sites.empty:
        return "No supply site loses capacity under these surges, so there is none to protect."
    top = sites.iloc[0]
    value, lowest = float(top["value_musd"]), float(top["lowest_served_fraction"])
    if value < NO_VALUE_MUSD:
        return "Protecting any one flooded site would not lower the plan's expected cost."
    of_sites = f"asset_id <> {sql_literal(EVERY_SITE)}"
    top_row = f"asset_id = {sql_literal(top['asset_id'])}"
    most_valuable = scope.rows("asset_id AS value", PROTECTION_TABLE, of_sites)
    site_cited = book.cite_artifact(
        scope, str(top["asset_id"]), value=str(top["asset_id"]), recomputes=True,
        text=f"Flooded site whose protection is worth most to the plan: {top['asset_id']}",
        sql=f"{most_valuable}\nORDER BY value_musd DESC, asset_id\nLIMIT 1",
    )
    value_cited = book.cite_artifact(
        scope, musd(value), value=value,
        text=f"Expected plan cost a year of protecting {top['asset_id']} saves, in $M: {value:.4f}",
        sql=scope.select("max(value_musd)", PROTECTION_TABLE, top_row),
    )
    lowest_cited = book.cite_artifact(
        scope, service(lowest), value=lowest,
        text=f"Lowest served fraction in any case with {top['asset_id']} protected: {lowest:.4f}",
        sql=scope.select("max(lowest_served_fraction)", PROTECTION_TABLE, top_row),
    )
    meets = "meets" if lowest >= SERVICE_TARGET else "misses"
    rests_on = (
        "The storm is certain in this run." if storm_certain else "The value rests on the assumed surge probabilities."
    )
    return (
        f"The flooded site most worth protecting is {site_cited}: it saves {value_cited} of expected cost in the "
        f"plan year, the most a year of protection is worth to the plan, and leaves a worst case of "
        f"{lowest_cited}, which {meets} the {SERVICE_TARGET:.0%} target of R2. {rests_on} It prices unserved gas "
        "at the filed penalty only and leaves out repair costs and safety, so on those counts it understates what "
        "protection is worth. The plan also sees each weather year's demand in advance, which could bias it "
        "either way."
    )


def _protection_paragraph(plan, scope: Scope, book: ClaimBook) -> str:
    if plan.site_protection.empty:
        return ""
    sentence = _protection_sentence(plan.site_protection, storm_is_certain(plan.surge_outcomes), scope, book)
    return f"<p>{sentence}</p>"


def flood_section(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    heading = '<h2 id="flood">Flood risk</h2>'
    plan = arts.plan
    premium = strategy_row(plan, OPTIMISED).get("flood_risk_premium_musd")
    if plan.surge_outcomes.empty or premium is None or pd.isna(premium):
        return f"{heading}\n<p>This run weighed no storm surge, so it states no flood risk.</p>"
    scope = Scope(ctx.run_id, plan)
    premium = float(premium)
    premium_cited = book.cite_artifact(
        scope, musd(premium), value=premium,
        text=f"Flood risk premium of the optimised plan in sample, in $M: {premium:.4f}",
        sql=scope.select(
            "max(flood_risk_premium_musd)", "art_plan_strategies", f"strategy = {sql_literal(OPTIMISED)}"
        ),
    )
    lowest_average = cite_lowest_year_served(plan, scope, book, OPTIMISED)
    surges = plan.surge_outcomes
    return f"""{heading}
<p><strong>Weighing storm surges adds {premium_cited} to the expected cost of the optimised plan on the weather
years it was fitted to.</strong></p>
{_surge_table(surges, scope, book)}
<p>{_probability_note(surges)}</p>
<p>The weather-year figures elsewhere in this brief are averages over these surge states, and the lowest of those
averages for the optimised plan is {lowest_average}. An average can hide a worse storm, so R2 is judged on the
single worst case.
{_worst_case_sentence(surges, scope, book)}</p>
<p>{_commitment_sentence(arts, scope, book)}</p>
{_protection_paragraph(plan, scope, book)}"""
