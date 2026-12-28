"""Write "Flood risk": storm surges, the worst case, site protection and the service target."""

from __future__ import annotations

import pandas as pd

from citygate.core.contracts import EVERY_SITE, NO_SITE, RESOURCES
from citygate.decision.capacity_bound import summarise_capacity_bound
from citygate.decision.planning import (
    CEILING_SHORT,
    NO_PLAN_MEETS,
    OPTIMISED,
    TARGET_MET,
    UNDECIDED,
    MovedCommitments,
    commitments_moved_by_flood,
    sites_by_value,
)
from citygate.report.fmt import joined
from citygate.report.sections_flood import SAME_SERVICE, storm_is_certain, surge_label
from citygate.report.sections_plan import SERVICE_TARGET, at_limit_clause, limits_in_words
from citygate.results.fmt import NO_DIFFERENCE_MUSD, markdown_table, month_name, served
from citygate.results.readings import SHARE_TOLERANCE, Tables, strategies_by_name


def flood_section(tables: Tables) -> str:
    premium = float(strategies_by_name(tables).loc[OPTIMISED, "flood_risk_premium_musd"])
    surges = tables["art_plan_surge_outcomes"]
    return "\n\n".join([
        f"Weighing storm surges adds ${premium:,.2f}M to the expected cost of the optimised plan on the fitted years.",
        _surge_table(surges, tables["art_capacity_surge_states"]),
        f"{_probability_note(surges)} {_worst_case_sentences(tables)}",
        _moved_by_flood_sentence(commitments_moved_by_flood(
            tables["art_supply_plan"], tables["art_maintenance_schedule"]
        )),
        _protection_section(tables["art_site_protection"], storm_is_certain(surges)),
        _service_target_section(tables["art_service_target"]),
    ])


def _capacity_lost(states: pd.DataFrame) -> str:
    """The largest share of each resource a surge takes away in any month."""
    lost = {resource: float(states[f"{resource}_lost"].max()) for resource in RESOURCES}
    taken = [f"{share:.0%} of {resource}" for resource, share in lost.items() if share > SHARE_TOLERANCE]
    return joined(taken) or "none"


def _surge_table(surges: pd.DataFrame, states: pd.DataFrame) -> str:
    rows = [
        [
            surge_label(float(surge_m)),
            f"{outcomes['probability'].iloc[0]:.0%}",
            _capacity_lost(states[states["surge_m"] == surge_m]),
            served(outcomes["served_fraction"].min()),
        ]
        for surge_m, outcomes in surges.groupby("surge_m")
    ]
    header = ["Storm surge", "Probability", "Capacity lost", "Lowest share of demand served in any weather year"]
    return markdown_table(header, rows)


def _probability_note(surges: pd.DataFrame) -> str:
    if storm_is_certain(surges):
        return "This run set that storm as certain to happen."
    return (
        "The probabilities are assumptions of the twin, not measured. Unserved gas costs the filed penalty only, "
        "and repair costs and safety are left out, so on those counts the premium understates what flood risk "
        "costs. Until the storm month the plan adjusts in the same way whether or not the storm will come. It "
        "still sees each weather year's demand in advance, which could bias the premium either way."
    )


def _worst_case_sentences(tables: Tables) -> str:
    """The lowest service of any weather year, both averaged over the surges and under the worst of them."""
    surges = tables["art_plan_surge_outcomes"]
    years = tables["art_plan_strategy_outcomes"]
    lowest_average = years.loc[years["strategy"] == OPTIMISED, "served_fraction"].min()
    lowest = surges["served_fraction"].min()
    sentence = (
        "Figures per weather year are averages over the surge states, and the lowest of those averages for the "
        f"optimised plan is {served(lowest_average)}. "
    )
    if lowest >= 1 - SAME_SERVICE:
        return sentence + "Every weather year is served in full under every surge state."

    worst = surges[surges["served_fraction"] <= lowest + SAME_SERVICE]
    worst_years = sorted(worst["weather_year"].unique())
    year_word = "weather years" if len(worst_years) > 1 else "weather year"
    in_years = f"{year_word} {joined([str(int(year)) for year in worst_years])}"
    heights = sorted(float(surge) for surge in worst["surge_m"].unique())
    if len(heights) == surges["surge_m"].nunique() > 1:
        where = "under every surge state alike"
    else:
        # Tied states each give that service alone, so they read as alternatives.
        labels = ["no surge" if height == 0 else f"a {surge_label(height)}" for height in heights]
        where = "with " + ("either " + " or ".join(labels) if len(labels) > 1 else labels[0])
    sentence += f"The lowest single case serves {served(lowest)} of demand, in {in_years} {where}."
    return sentence + _capacity_bound_sentence(surges, lowest)


def _capacity_bound_sentence(surges: pd.DataFrame, lowest: float) -> str:
    """Whether any plan could have served the worst case better, and what the target would take."""
    bound = summarise_capacity_bound(surges, SERVICE_TARGET)
    if bound is None:
        return ""
    ceiling = served(bound.lowest_served_fraction)
    if bound.lowest_served_fraction >= SERVICE_TARGET:
        return (
            f" The most that could be served in the worst case is {ceiling}, so capacity does not rule out the target."
        )
    at_ceiling = bound.is_reached_by(lowest)
    reached = "which the optimised plan reaches" if at_ceiling else "above the optimised plan's worst case"
    limits = at_limit_clause(bound.limits, limits_in_words(bound.limits)) if bound.limits else ""
    return (
        f" No commitment could serve more than {ceiling} in the worst case, {reached}, and reaching "
        f"{SERVICE_TARGET:.0%} needs {bound.shortfall_mmcf:,.0f} MMcf more gas in the months that run short{limits}."
    )


def _moved_by_flood_sentence(moved: MovedCommitments) -> str:
    if not moved.count:
        return (
            "Flood risk changed none of the optimised plan's commitments: its pipeline nominations, peaking "
            "contracts and overhaul timing are those of the plan fitted with no storm possible."
        )
    parts = []
    if moved.nomination_months:
        parts.append(f"pipeline nominations in {joined([month_name(m) for m in moved.nomination_months])}")
    if moved.peaking_months:
        parts.append(f"peaking contracts in {joined([month_name(m) for m in moved.peaking_months])}")
    parts += [f"the timing of the {asset_id} overhaul" for asset_id in moved.overhauls]
    return f"Flood risk changed these commitments of the optimised plan: {'; '.join(parts)}."


def _protection_section(site_protection: pd.DataFrame, storm_certain: bool) -> str:
    """Which flooded sites are worth protecting, and up to what cost a year."""
    sites = sites_by_value(site_protection)
    if sites.empty:
        return "No supply site loses capacity under these surges, so there is none to protect."
    every_site = site_protection[site_protection["asset_id"] == EVERY_SITE]
    rows = [
        [
            row.asset_id,
            row.resource if pd.notna(row.resource) else "",
            f"{row.value_musd:,.2f}",
            served(row.lowest_served_fraction),
            "yes" if row.lowest_served_fraction >= SERVICE_TARGET else "no",
        ]
        for row in pd.concat([sites, every_site]).itertuples()
    ]
    header = [
        "Site protected", "Feeds", "Expected plan cost saved a year ($M)",
        "Lowest single case served", f"Meets the {SERVICE_TARGET:.0%} target",
    ]
    return "\n\n".join([
        "### Protecting sites from flood", _protection_lead(sites.iloc[0], storm_certain), markdown_table(header, rows),
    ])


def _protection_lead(top: pd.Series, storm_certain: bool) -> str:
    if top["value_musd"] < NO_DIFFERENCE_MUSD:
        found = "Protecting any one flooded site changes expected cost by less than $0.1M."
    else:
        meets = "meets" if top["lowest_served_fraction"] >= SERVICE_TARGET else "misses"
        found = (
            f"The site most worth protecting is {top['asset_id']}: up to ${top['value_musd']:,.2f}M a year to the "
            f"plan, and with it protected the worst case {meets} the {SERVICE_TARGET:.0%} target."
        )
    rests_on = (
        "The storm is certain in this run."
        if storm_certain
        else "It holds under the surge probabilities above, which are assumptions of the twin."
    )
    return (
        f"{found} Each row re-solves the optimised plan with that protection. The saving is the most a year of "
        f"protection is worth to the plan. {rests_on} Unserved gas costs the filed penalty only, and repair costs "
        "and safety are left out, so on those counts the saving understates what protection is worth. The plan "
        "also sees each weather year's demand in advance, which could bias it either way. Protecting a site need "
        "not lift the worst case when another resource binds."
    )


def _service_target_section(service_target: pd.DataFrame) -> str:
    """What it costs to meet R2 in every case, with nothing protected and with each protection."""
    reasons = {
        CEILING_SHORT: "no, today's contracted capacity rules it out",
        NO_PLAN_MEETS: "no, no one plan serves every case",
        UNDECIDED: "not known, the solver ran out of time",
    }
    rows = []
    for row in service_target.itertuples():
        site = "none" if row.asset_id == NO_SITE else row.asset_id
        if row.status != TARGET_MET:
            rows.append([site, reasons[row.status], "", "", "", "", "", "", ""])
            continue
        worth = "" if pd.isna(row.protection_value_musd) else f"{row.protection_value_musd:,.2f}"
        rows.append([
            site, "yes", f"{row.expected_cost_musd:,.2f}", f"{row.added_cost_musd:+,.2f}", worth,
            served(row.lowest_served_fraction), f"{row.nominated_mmcf:,.0f}", row.peaking_months,
            row.overhaul_months,
        ])
    header = [
        "Site protected", "R2 met", "Expected cost ($M)", "Change from the optimised plan ($M)",
        "Protection worth under R2 ($M)", "Lowest single case served", "Nominated (MMcf)", "Peaking months",
        "Overhaul months",
    ]
    unprotected = service_target.set_index("asset_id").loc[NO_SITE]
    worth_notes = {
        TARGET_MET: "Protection's worth under R2 is what it takes off the cost of the unprotected row.",
        UNDECIDED: "With nothing protected the solver could not tell whether a plan meets R2, so protection's worth "
        "under it has no dollar figure.",
    }
    worth_note = worth_notes.get(
        unprotected["status"],
        "With nothing protected no plan within today's contracts meets R2, so protection's worth under it has no "
        "dollar figure.",
    )
    return "\n\n".join([
        "#### What meeting R2 costs",
        f"Each row is the cheapest plan that serves at least {SERVICE_TARGET:.0%} of demand in every fitted weather "
        f"year under every surge state (R2), with the caveats of the table above. {worth_note}",
        markdown_table(header, rows),
    ])
