"""The decision: bottom line, requirements check, the two plans side by side and the contract terms."""

from __future__ import annotations

import json
from dataclasses import dataclass

import pandas as pd

from citygate.core.contracts import EVERY_SITE, NO_SITE
from citygate.decision.break_even import DEMAND_LEVEL, move_words
from citygate.decision.capacity_bound import BoundSummary, shortfall_to_target_sql, summarise_capacity_bound
from citygate.decision.planning import (
    MEAN_WEATHER,
    NO_PLAN_MEETS,
    OPTIMISED,
    OPTIMISED_OUT_OF_SAMPLE,
    PERFECT_WEATHER,
    RULE_OF_THUMB,
    RULE_OF_THUMB_OUT_OF_SAMPLE,
    SERVICE_TARGET,
    TARGET_MET,
    UNDECIDED,
    sites_by_value,
)
from citygate.decision.sensitivity import SYNTHETIC
from citygate.report.evidence import DOCUMENT, SQL, ClaimBook, Scope, esc, sql_literal
from citygate.report.fmt import analysis, joined, month_key, month_label, musd, plain, served_percent, table, tag
from citygate.report.inputs import BriefArtifacts, BriefContext

HELD_OUT_NAMES = {OPTIMISED: OPTIMISED_OUT_OF_SAMPLE, RULE_OF_THUMB: RULE_OF_THUMB_OUT_OF_SAMPLE}
STRATEGY_TITLES = {OPTIMISED: "Optimised plan", RULE_OF_THUMB: "Rule of thumb"}

# A served fraction within three points of the target is a partial pass.
SERVICE_PARTIAL = SERVICE_TARGET - 0.03


def service(fraction: float) -> str:
    return served_percent(fraction, SERVICE_TARGET)

REQUIREMENTS: tuple[tuple[str, str], ...] = (
    ("R1", "Expected service at least 98 percent"),
    ("R2", "Service at least 98 percent in every weather year the plan was fitted to, under every storm surge"),
    ("R3", "Expected cost no higher than the rule of thumb"),
)


@dataclass(frozen=True)
class Cell:
    verdict: str  # Y, P, N or unknown
    detail: str  # html, with its citation
    note: str = ""  # html explaining the verdict; both strategies can share it


def strategy_row(plan, name: str) -> pd.Series:
    rows = plan.strategies[plan.strategies["strategy"] == name]
    if rows.empty:
        raise ValueError(f"SupplyPlan.strategies has no {name!r} row; found {list(plan.strategies['strategy'])}")
    return rows.iloc[0]


# Each strategy figure is the mean of this column over the strategy's weather years.
OUTCOME_COLUMN_OF = {"expected_cost_musd": "total_cost_musd", "served_fraction": "served_fraction"}
STRATEGY_OUTCOMES_TABLE = "art_plan_strategy_outcomes"


def _of_strategy(strategy: str) -> str:
    return f"strategy = {sql_literal(strategy)}"


def cite_strategy_figure(
    book: ClaimBook, scope: Scope, shown: str, *, strategy: str, column: str, text: str, value: float,
    verdict: str = "",
) -> str:
    """Recompute a strategy's figure as the mean over its weather years."""
    sql = scope.select(f"avg({OUTCOME_COLUMN_OF[column]})", STRATEGY_OUTCOMES_TABLE, _of_strategy(strategy))
    return book.cite_artifact(
        scope, shown, text=text, value=value, sql=sql, recomputes=True, verdict=verdict,
    )


def strategy_years(plan, strategy: str) -> pd.DataFrame:
    """The strategy's outcome in each weather year, averaged over the surge states."""
    return plan.strategy_outcomes[plan.strategy_outcomes["strategy"] == strategy]


def cite_lowest_year_served(
    plan, scope: Scope, book: ClaimBook, strategy: str, *, verdict: str = "", shown: str | None = None,
) -> str:
    worst = float(strategy_years(plan, strategy)["served_fraction"].min())
    title = STRATEGY_TITLES[strategy]
    return book.cite_artifact(
        scope, shown or service(worst), value=worst, recomputes=True, verdict=verdict,
        text=f"{title}: served fraction in its worst weather year, averaged over surge states: {worst:.4f}",
        sql=scope.select("min(served_fraction)", STRATEGY_OUTCOMES_TABLE, _of_strategy(strategy)),
    )


SURGE_OUTCOMES_TABLE = "art_plan_surge_outcomes"


def lowest_case_served(plan, strategy: str) -> float | None:
    """The strategy's single worst case: the lowest served fraction in any fitted weather year under any surge.

    Only the optimised plan keeps a row per surge state; the other strategies keep their worst case as a column.
    None when the run did not store it.
    """
    if strategy == OPTIMISED:
        return float(plan.surge_outcomes["served_fraction"].min())
    lowest = strategy_row(plan, strategy).get("lowest_served_fraction")
    return None if lowest is None or pd.isna(lowest) else float(lowest)


def cite_lowest_case_served(
    plan, scope: Scope, book: ClaimBook, strategy: str, lowest: float, *, verdict: str = "",
    shown: str | None = None,
) -> str:
    text = (
        f"{STRATEGY_TITLES[strategy]}: lowest served fraction in any weather year it was fitted to, under any "
        f"storm surge: {lowest:.4f}"
    )
    if strategy == OPTIMISED:
        sql = scope.select("min(served_fraction)", SURGE_OUTCOMES_TABLE)
        return book.cite_artifact(scope, shown or service(lowest), value=lowest, text=text, sql=sql, recomputes=True,
                                  verdict=verdict)
    sql = scope.select("max(lowest_served_fraction)", "art_plan_strategies", _of_strategy(strategy))
    return book.cite_artifact(scope, shown or service(lowest), value=lowest, text=text, sql=sql, verdict=verdict)


PROTECTION_TABLE = "art_site_protection"
# A value below this would print as $0.00M.
NO_VALUE_MUSD = 0.005


def _of_site(asset_id: str) -> str:
    return f"asset_id = {sql_literal(asset_id)}"


def _cite_first_site_by_value(
    scope: Scope, book: ClaimBook, asset_id: str, *, text: str, conditions: tuple[str, ...] = (),
) -> str:
    most_valuable = scope.rows(
        "asset_id AS value", PROTECTION_TABLE, f"asset_id <> {sql_literal(EVERY_SITE)}", *conditions,
    )
    return book.cite_artifact(
        scope, asset_id, value=asset_id, recomputes=True, text=f"{text}: {asset_id}",
        sql=f"{most_valuable}\nORDER BY value_musd DESC, asset_id\nLIMIT 1",
    )


def cite_most_valuable_site(scope: Scope, book: ClaimBook, asset_id: str) -> str:
    return _cite_first_site_by_value(
        scope, book, asset_id, text="Flooded site whose protection is worth most to the plan",
    )


def cite_protection_value(scope: Scope, book: ClaimBook, asset_id: str, value: float) -> str:
    return book.cite_artifact(
        scope, musd(value), value=value,
        text=f"Expected plan cost a year of protecting {asset_id} saves, in $M: {value:.4f}",
        sql=scope.select("max(value_musd)", PROTECTION_TABLE, _of_site(asset_id)),
    )


def cite_protected_lowest_served(scope: Scope, book: ClaimBook, asset_id: str, lowest: float) -> str:
    return book.cite_artifact(
        scope, service(lowest), value=lowest,
        text=f"Lowest served fraction in any case with {asset_id} protected: {lowest:.4f}",
        sql=scope.select("max(lowest_served_fraction)", PROTECTION_TABLE, _of_site(asset_id)),
    )


def has_held_out(plan) -> bool:
    """Whether the plan was also scored on weather years its commitments were not fitted to."""
    return set(HELD_OUT_NAMES.values()) <= set(plan.strategies["strategy"])


def _judged(plan, name: str) -> str:
    """The row a strategy is judged on: out of sample where the plan holds it."""
    return HELD_OUT_NAMES[name] if has_held_out(plan) else name


@dataclass(frozen=True)
class Comparison:
    """The optimised plan against another strategy, both on the same kind of weather years."""

    optimised_name: str
    baseline_name: str
    optimised_cost: float
    baseline_cost: float

    @property
    def saving(self) -> float:
        return self.baseline_cost - self.optimised_cost


def _compare(plan, *, held_out: bool) -> Comparison:
    optimised, rule = (HELD_OUT_NAMES[n] if held_out else n for n in (OPTIMISED, RULE_OF_THUMB))
    return Comparison(
        optimised, rule,
        float(strategy_row(plan, optimised)["expected_cost_musd"]),
        float(strategy_row(plan, rule)["expected_cost_musd"]),
    )


def cost_gap_sql(scope: Scope, comparison: Comparison, template: str = "{baseline} - {opt}") -> str:
    """SQL over both strategies' costs; ``template`` uses {baseline} and {opt} for the two expected costs."""
    def expected_cost(name: str) -> str:
        return scope.rows("avg(total_cost_musd)", STRATEGY_OUTCOMES_TABLE, _of_strategy(name))

    baseline = f"({expected_cost(comparison.baseline_name)})"
    optimised = f"({expected_cost(comparison.optimised_name)})"
    return f"SELECT {template.format(baseline=baseline, opt=optimised)} AS value"


def _peaking_months(plan) -> list[str]:
    by_month = plan.by_month
    active = by_month["peaking_active"].astype(float) > 0
    return [month_key(m) for m in by_month.loc[active, "month"]]


# The SQL condition for a month whose peaking contract is active, shared with the monthly table.
PEAKING_CONTRACTED = "CAST(peaking_active AS INTEGER) > 0"


def _peaking_filter() -> str:
    return PEAKING_CONTRACTED


@dataclass(frozen=True)
class CitedComparison:
    optimised: str
    rule: str
    saving: str
    saving_percent: str  # empty when the rule of thumb costs nothing
    served: str

    @property
    def saving_with_percent(self) -> str:
        return self.saving + (f" ({self.saving_percent})" if self.saving_percent else "")


def _cite_comparison(
    plan, scope: Scope, book: ClaimBook, comparison: Comparison, sample: str,
) -> CitedComparison:
    """Cite both costs, the saving and the service of one comparison; ``sample`` names its weather years."""
    saving = comparison.saving
    served = float(strategy_row(plan, comparison.optimised_name)["served_fraction"])
    optimised = cite_strategy_figure(
        book, scope, musd(comparison.optimised_cost), strategy=comparison.optimised_name, column="expected_cost_musd",
        text=f"Expected cost of the optimised plan {sample}, in $M: {comparison.optimised_cost:.2f}",
        value=comparison.optimised_cost,
    )
    rule = cite_strategy_figure(
        book, scope, musd(comparison.baseline_cost), strategy=comparison.baseline_name, column="expected_cost_musd",
        text=f"Expected cost of the rule of thumb {sample}, in $M: {comparison.baseline_cost:.2f}",
        value=comparison.baseline_cost,
    )
    saving_cited = book.cite_artifact(
        scope, musd(abs(saving)),
        text=f"Saving of the optimised plan against the rule of thumb {sample}, in $M: {saving:.2f}",
        value=saving, sql=cost_gap_sql(scope, comparison), recomputes=True,
    )
    percent_cited = ""
    if comparison.baseline_cost > 0:
        saving_percent = 100.0 * saving / comparison.baseline_cost
        percent_cited = book.cite_artifact(
            scope, f"{abs(saving_percent):.1f}%",
            text=f"Saving of the optimised plan against the rule of thumb {sample}, in percent: {saving_percent:.2f}",
            value=saving_percent, sql=cost_gap_sql(scope, comparison, "100.0 * ({baseline} - {opt}) / {baseline}"),
            recomputes=True,
        )
    served_cited = cite_strategy_figure(
        book, scope, service(served), strategy=comparison.optimised_name, column="served_fraction",
        text=f"Expected served fraction of the optimised plan {sample}: {served:.4f}", value=served,
    )
    return CitedComparison(optimised, rule, saving_cited, percent_cited, served_cited)


def _direction(comparison: Comparison) -> str:
    return "less" if comparison.saving >= 0 else "more"


def storm_is_certain(surges: pd.DataFrame) -> bool:
    """Whether the run set a storm as certain (``storm_surge_m``), so no assumed probability enters its figures."""
    heights = surges["surge_m"].unique()
    return len(heights) == 1 and heights[0] > 0


def _first_protection_meeting_target(plan) -> pd.Series | None:
    """The most valuable protection whose re-solved plan, with no target set, meets R2; None if none does."""
    if plan.site_protection.empty:
        return None
    sites = sites_by_value(plan.site_protection)
    meeting = sites[sites["lowest_served_fraction"] >= SERVICE_TARGET]
    return None if meeting.empty else meeting.iloc[0]


def _protecting_site_that_meets_target(plan, scope: Scope, book: ClaimBook) -> str:
    """What protecting one flooded site would do for R2; empty when no single protection would meet it."""
    site = _first_protection_meeting_target(plan)
    if site is None:
        return ""
    sites = sites_by_value(plan.site_protection)
    asset_id = str(site["asset_id"])
    value, lowest = float(site["value_musd"]), float(site["lowest_served_fraction"])
    if asset_id == str(sites.iloc[0]["asset_id"]):
        site_cited = cite_most_valuable_site(scope, book, asset_id)
    else:
        site_cited = _cite_first_site_by_value(
            scope, book, asset_id, text="Most valuable flooded site whose protection meets the service target",
            conditions=(f"lowest_served_fraction >= {SERVICE_TARGET!r}",),
        )
    lowest_cited = cite_protected_lowest_served(scope, book, asset_id, lowest)
    sentence = f" Protecting {site_cited} from flood would meet it, with a worst case of {lowest_cited}"
    if value < NO_VALUE_MUSD:
        return f"{sentence}."
    value_cited = cite_protection_value(scope, book, asset_id, value)
    rests_on = "with the storm certain in this run" if storm_is_certain(plan.surge_outcomes) else (
        "under assumed surge probabilities"
    )
    return (
        f"{sentence}, and save {value_cited} of expected cost a year ({rests_on}; it leaves out repair costs and "
        "safety)."
    )


BREAK_EVEN_TABLE = "art_break_even"
# A judgement: an assumed figure could well be off by 2% or less, so only a move that small leaves the verdict
# resting on how accurate the assumptions are.
SMALL_MOVE = 0.02


def _break_even_sentence(plan, scope: Scope, book: ClaimBook) -> str:
    """How small a move in one assumption would let one plan meet R2; empty when none is known.

    It names the smallest move in a synthetic capacity or limit, and the move in demand.
    """
    if plan.break_even.empty:
        return ""
    # A move of zero means a plan meets R2 on today's inputs, which the price item states.
    moves = plan.break_even[plan.break_even["plan_move"] > 0]
    capacities = moves[moves["source"] == SYNTHETIC].sort_values("plan_move", kind="stable").head(1)
    named = [_cite_move(scope, book, row) for row in capacities.itertuples()]
    named += [_cite_move(scope, book, row) for row in moves[moves["input"] == DEMAND_LEVEL].itertuples()]
    if not named:
        return ""
    sentence = f" One plan would meet R2 with {' or '.join(named)}"
    if capacities.empty:
        return f"{sentence}."
    smallest = capacities.iloc[0]
    assumed = "capacities and limits" if "limit" in smallest["input"].lower() else "capacities"
    sentence += f"; the {assumed} are assumptions of the twin, not data"
    if smallest["plan_move"] <= SMALL_MOVE:
        sentence += ", so the verdict turns on how accurate they are"
    return f"{sentence}."


def _cite_move(scope: Scope, book: ClaimBook, row) -> str:
    words = move_words(row.input, row.direction)
    cited = book.cite_artifact(
        scope, f"{row.plan_move:.1%}", value=float(row.plan_move),
        text=f"A move of one input that lets one plan meet R2: {row.plan_move:.1%} {words}",
        sql=scope.select("max(plan_move)", BREAK_EVEN_TABLE, f"input = {sql_literal(row.input)}"),
    )
    return f"{cited} {words}"


def _service_target_item(plan, scope: Scope, book: ClaimBook) -> str:
    """Whether the optimised plan meets R2 and, if not, why and what would fix it."""
    worst = _cite_worst_case(plan, scope, book, OPTIMISED)
    if worst is None:
        return ""
    cases = "weather year" if plan.surge_outcomes.empty else "weather year and storm surge"
    requirement = f"R2 (at least {SERVICE_TARGET:.0%} of demand served in every {cases} it was fitted to)"
    if worst.verdict == "Y":
        return f"<li>The plan meets {requirement}: the worst case serves {worst.cited}.</li>"
    reasons = _why_service_target_is_missed(plan, scope, book, worst, requirement)
    return f"<li>{reasons}{_break_even_sentence(plan, scope, book)}</li>"


def _why_service_target_is_missed(plan, scope: Scope, book: ClaimBook, worst, requirement: str) -> str:
    """The miss, what stands behind it and whether protecting a site would fix it."""
    missed = f"The plan misses {requirement}: the worst case serves {worst.cited}"
    bound = summarise_capacity_bound(plan.surge_outcomes, SERVICE_TARGET)
    if _falls_short_of_its_ceiling(bound, worst.served):
        # The ceiling chooses commitments for each case alone, knowing it, so it is an upper bound on what any
        # plan could serve there, not a level one set of commitments is shown to reach in every case.
        ceiling = _cite_ceiling(bound, scope, book)
        if bound.lowest_served_fraction < SERVICE_TARGET:
            return (
                f"{missed}. No commitment could serve more than {ceiling} in the worst case, so capacity rules "
                "out the target there, and the plan falls short even of that ceiling."
            )
        return (
            f"{missed}. Commitments chosen for each case alone, knowing it, could serve up to {ceiling} in "
            "the worst case, so capacity alone does not explain the miss."
        )

    at_ceiling = bound is not None and bound.lowest_served_fraction < SERVICE_TARGET
    protection = _protecting_site_that_meets_target(plan, scope, book)
    if protection:
        limit = ""
        if at_ceiling:
            limit = f", and no commitment could serve more than {_cite_ceiling(bound, scope, book)} there"
        return f"{missed}{limit}.{protection}"
    if not at_ceiling:
        return f"{missed}."
    return (
        f"{missed}. This is a capacity limit: no commitment could serve more than "
        f"{_cite_ceiling(bound, scope, book)} there, and reaching {SERVICE_TARGET:.0%} needs "
        f"{_cite_shortfall(bound, scope, book)} more gas in the months that run short."
    )


def _falls_short_of_its_ceiling(bound, lowest_served: float) -> bool:
    """Whether the plan's worst case is below what commitments chosen case by case could serve there."""
    return bound is not None and not bound.is_reached_by(lowest_served)


def _protection_named_by_r2_item(plan, lowest_served: float) -> str | None:
    """The site the R2 item names as meeting R2, so the price item does not name it a second time."""
    if _falls_short_of_its_ceiling(summarise_capacity_bound(plan.surge_outcomes, SERVICE_TARGET), lowest_served):
        return None  # that branch of the R2 item names no protection
    site = _first_protection_meeting_target(plan)
    return None if site is None else str(site["asset_id"])


SERVICE_TARGET_TABLE = "art_service_target"


def _cite_service_target_figure(
    scope: Scope, book: ClaimBook, column: str, asset_id: str, value: float, text: str,
) -> str:
    return book.cite_artifact(
        scope, musd(abs(value)), value=value, text=f"{text}, in $M: {value:.4f}",
        sql=scope.select(f"max({column})", SERVICE_TARGET_TABLE, _of_site(asset_id)),
    )


def best_site_under_target(service_target: pd.DataFrame) -> pd.Series | None:
    """The single flooded site whose protected plan meets the target most cheaply, if any does."""
    sites = service_target[
        ~service_target["asset_id"].isin([NO_SITE, EVERY_SITE]) & (service_target["status"] == TARGET_MET)
    ]
    if sites.empty:
        return None
    return sites.sort_values(["expected_cost_musd", "asset_id"]).iloc[0]


def _protection_meets_target_alone(plan, asset_id: str) -> bool:
    """Whether protecting the site meets the target with no change to how the plan is chosen."""
    row = plan.site_protection[plan.site_protection["asset_id"] == asset_id]
    return float(row["lowest_served_fraction"].iloc[0]) >= SERVICE_TARGET


def _worth_under_target(plan, scope: Scope, book: ClaimBook, site: pd.Series) -> str:
    """The second half of the sentence when the plan's own commitments can meet the target."""
    asset_id, worth = str(site["asset_id"]), float(site["protection_value_musd"])
    if worth < NO_VALUE_MUSD:
        return "; protecting one flooded site would not lower that cost."
    worth_cited = _cite_service_target_figure(
        scope, book, "protection_value_musd", asset_id, worth,
        f"What protecting {asset_id} is worth a year to a plan that must meet R2",
    )
    saved = float(plan.site_protection.set_index("asset_id").loc[asset_id, "value_musd"])
    if _protection_meets_target_alone(plan, asset_id) and saved >= NO_VALUE_MUSD:
        start = (
            f"; protecting {esc(asset_id)} meets it and saves "
            f"{cite_protection_value(scope, book, asset_id, saved)}, so protection is"
        )
    else:
        start = f"; protecting {esc(asset_id)} lowers that cost, and is"
    return f"{start} worth up to {worth_cited} a year to the plan under R2."


def _more_or_less(change_musd: float) -> str:
    return "more" if change_musd >= 0 else "less"


def _cost_of_target_item(plan, scope: Scope, book: ClaimBook) -> str:
    """What meeting R2 costs and what protection is then worth; empty when the plan already meets it."""
    lowest = lowest_case_served(plan, OPTIMISED) if not plan.surge_outcomes.empty else None
    if plan.service_target.empty or lowest is None or lowest >= SERVICE_TARGET:
        return ""
    unprotected = plan.service_target.set_index("asset_id").loc[NO_SITE]
    if unprotected["status"] == TARGET_MET:
        sentence = _price_within_contracts(plan, scope, book, float(unprotected["added_cost_musd"]))
    else:
        sentence = _without_a_plan_of_its_own(plan, scope, book, str(unprotected["status"]), lowest)
    if not sentence:
        return ""
    rests_on = "The storm is certain in this run" if storm_is_certain(plan.surge_outcomes) else (
        "These figures rest on assumed surge probabilities"
    )
    return (
        f"<li>{sentence} {rests_on}. Unserved gas costs the filed penalty only, and repair costs and safety are "
        "left out, so on those counts what protection is worth is understated. The plan also sees each weather year's "
        "demand in advance, which could bias it either way.</li>"
    )


def _price_within_contracts(plan, scope: Scope, book: ClaimBook, added: float) -> str:
    """The price of meeting R2 when the plan's own commitments can, and what protection is then worth."""
    added_cited = _cite_service_target_figure(
        scope, book, "added_cost_musd", NO_SITE, added,
        "Change in expected cost a year from meeting R2 through the plan's own commitments, within today's "
        "contracts",
    )
    site = best_site_under_target(plan.service_target)
    ending = "." if site is None else _worth_under_target(plan, scope, book, site)
    return (
        f"Meeting R2 through the plan's own commitments, within today's contracts, would cost {added_cited} a year "
        f"{_more_or_less(added)}{ending}"
    )


# What the price item says when nothing protected gives a plan that meets R2. A capacity limit is left to the R2
# item, which names the ceiling and the gas the target needs.
_NO_UNPROTECTED_PLAN = {
    NO_PLAN_MEETS: (
        "Even so, no one plan within today's contracts meets R2 in every case with nothing protected: the "
        "commitments that serve one case leave another short."
    ),
    UNDECIDED: (
        "The solver ran out of time before it could tell whether a plan within today's contracts meets R2 with "
        "nothing protected."
    ),
}


def _without_a_plan_of_its_own(plan, scope: Scope, book: ClaimBook, status: str, lowest: float) -> str:
    """The item when nothing protected meets R2: why, unless the R2 item says it, and the protection that does."""
    lead = _NO_UNPROTECTED_PLAN.get(status, "")
    site = best_site_under_target(plan.service_target)
    if site is None or str(site["asset_id"]) == _protection_named_by_r2_item(plan, lowest):
        return lead
    asset_id, added = str(site["asset_id"]), float(site["added_cost_musd"])
    added_cited = _cite_service_target_figure(
        scope, book, "added_cost_musd", asset_id, added,
        f"Change in expected cost a year from meeting R2 with {asset_id} protected",
    )
    protection = (
        f"With {esc(asset_id)} protected, the cheapest plan that meets R2 within today's contracts is expected to "
        f"cost {added_cited} a year {_more_or_less(added)} than today's optimised plan, not counting the cost of "
        "the protection."
    )
    return f"{lead} {protection}" if lead else protection


WEATHER_INFORMATION_TABLE = "art_weather_information"
WEATHER_PLAN_LABELS = {
    OPTIMISED: "Optimised plan",
    MEAN_WEATHER: "Plan for an average winter",
    PERFECT_WEATHER: "Perfect weather foresight",
}


def _average_winter_item(plan, scope: Scope, book: ClaimBook) -> str:
    """What planning for an average winter would cost over planning against every weather year."""
    if plan.weather_information.empty:
        return ""
    cost = plan.weather_information.set_index("plan")["expected_cost_musd"]
    extra = float(cost[MEAN_WEATHER] - cost[OPTIMISED])

    def cost_of(name: str) -> str:
        return scope.rows("max(expected_cost_musd)", WEATHER_INFORMATION_TABLE, f"plan = {sql_literal(name)}")

    cited = book.cite_artifact(
        scope, musd(abs(extra)), value=extra,
        text=f"Extra expected cost of planning for an average winter, in $M: {extra:.2f}",
        sql=f"SELECT ({cost_of(MEAN_WEATHER)}) - ({cost_of(OPTIMISED)}) AS value",
    )
    direction = "more" if extra >= 0 else "less"
    return (
        f"<li>A plan made for an average winter (the weather years' mean demand in each month) is expected to cost "
        f"{cited} a year {direction} than the optimised plan. Both are costed on the weather years the optimised "
        "plan was fitted to, which favours it.</li>"
    )


# Half a percent of the rule of thumb's cost: a judgement that a smaller gap is too slight to choose a plan on.
MATERIAL_SAVING_SHARE = 0.005
# 0.05 points of demand: a gap this small, inside the same verdict, is too slight to choose a plan on. A gap that
# changes a requirement's verdict counts whatever its size.
SERVICE_MATERIALITY = 0.0005
VERDICT_RANK = {"Y": 2, "P": 1, "N": 0}  # "unknown" has no rank, so it is never compared


@dataclass(frozen=True)
class ServiceCheck:
    """Where the optimised plan serves less than the rule of thumb, with the figures cited below the verdict."""

    item: str  # html list item citing every figure the shortfalls restate
    shortfalls: tuple[str, ...]  # plain clauses, one for each measure on which the optimised plan serves less
    complete: bool  # False when the run did not store a worst case for both plans


def _served_less(optimised: float, rule: float) -> bool:
    return rule - optimised > SERVICE_MATERIALITY


def _worse_verdict(optimised: str, rule: str) -> bool:
    ranked = optimised in VERDICT_RANK and rule in VERDICT_RANK
    return ranked and VERDICT_RANK[optimised] < VERDICT_RANK[rule]


def _served_pair(optimised: float, rule: float) -> tuple[str, str]:
    """Both fractions as printed, with a second decimal when one would hide the gap between them."""
    shown = service(optimised), service(rule)
    if shown[0] == shown[1] and _served_less(optimised, rule):
        return f"{optimised * 100:.2f}%", f"{rule * 100:.2f}%"
    return shown


def _check_service(plan, scope: Scope, book: ClaimBook) -> ServiceCheck:
    """Compare expected and worst-case service of the two plans, on the held-out years the cost is judged on."""
    names = (HELD_OUT_NAMES[OPTIMISED], HELD_OUT_NAMES[RULE_OF_THUMB])
    shortfalls = []

    expected = [float(strategy_row(plan, name)["served_fraction"]) for name in names]
    shown = _served_pair(*expected)
    expected_cited = [
        cite_strategy_figure(
            book, scope, figure, strategy=name, column="served_fraction", value=value,
            text=f"Expected served fraction of {name} on held-out weather years: {value:.4f}",
        )
        for name, figure, value in zip(names, shown, expected, strict=True)
    ]
    if _served_less(*expected):
        shortfalls.append(f"it is expected to serve {shown[0]} of demand against the rule of thumb's {shown[1]}")

    worst_year = [float(strategy_years(plan, name)["served_fraction"].min()) for name in names]
    shown = _served_pair(*worst_year)
    year_cited = [
        book.cite_artifact(
            scope, figure, value=value, recomputes=True,
            text=f"Served fraction of {name} in its worst held-out year, averaged over surge states: {value:.4f}",
            sql=scope.select("min(served_fraction)", STRATEGY_OUTCOMES_TABLE, _of_strategy(name)),
        )
        for name, figure, value in zip(names, shown, worst_year, strict=True)
    ]
    if _served_less(*worst_year):
        shortfalls.append(f"its worst held-out weather year serves {shown[0]} against the rule of thumb's {shown[1]}")

    item = (
        f"<li>The optimised plan is expected to serve {expected_cited[0]} of demand and the rule of thumb "
        f"{expected_cited[1]}. In the worst held-out weather year, averaged over surge states, the optimised plan "
        f"serves {year_cited[0]} and the rule of thumb {year_cited[1]}."
    )

    # Held-out years keep no figure per storm surge, so the single worst case comes from the fitted years.
    # A throwaway book first: the card cites these two only for a material shortfall or a worse verdict.
    fitted = [_cite_worst_case(plan, scope, ClaimBook(), name) for name in (OPTIMISED, RULE_OF_THUMB)]
    complete = None not in fitted
    material = complete and _served_less(fitted[0].served, fitted[1].served)
    if material or (complete and _worse_verdict(fitted[0].verdict, fitted[1].verdict)):
        shown = _served_pair(fitted[0].served, fitted[1].served)
        if material:
            shortfalls.append(
                f"its worst case in the years it was fitted to serves {shown[0]} against the rule of thumb's "
                f"{shown[1]}"
            )
        cited = [
            _cite_worst_case(plan, scope, book, name, shown=figure).cited
            for name, figure in zip((OPTIMISED, RULE_OF_THUMB), shown, strict=True)
        ]
        item += (
            f" In the worst case of the years they were fitted to, the optimised plan serves {cited[0]} and the "
            f"rule of thumb {cited[1]}."
        )

    return ServiceCheck(f"{item}</li>", tuple(shortfalls), complete)


def _verdict_trade_offs(cells: dict[str, list[Cell]]) -> list[str]:
    """Plain clauses naming the requirements on which the rule of thumb's verdict beats the optimised plan's."""
    pairs = zip(REQUIREMENTS, cells[OPTIMISED], cells[RULE_OF_THUMB], strict=True)
    worse = [(code, rule.verdict) for (code, _), optimised, rule in pairs
             if _worse_verdict(optimised.verdict, rule.verdict)]
    met = [code for code, rule_verdict in worse if rule_verdict == "Y"]
    nearer = [code for code, rule_verdict in worse if rule_verdict != "Y"]
    clauses = []
    if met:
        clauses.append(f"the rule of thumb meets {joined(met)} and the optimised plan does not")
    if nearer:
        clauses.append(f"the rule of thumb comes nearer {joined(nearer)} than the optimised plan")
    return clauses


def _recommendation(
    arts: BriefArtifacts, ctx: BriefContext, comparison: Comparison, check: ServiceCheck | None,
) -> str:
    """Which of the two plans the figures favour, and what that choice does not solve.

    ``check`` is None when the run stored no held-out weather years.
    """
    if check is None:
        return (
            "The run stored no held-out weather years. In sample the optimised plan cannot cost more than the rule "
            "of thumb by construction, because the rule's commitments are among its choices, so these figures do "
            "not test the saving and support no recommendation."
        )
    if comparison.saving <= 0:
        return (
            "The optimised plan is not expected to cost less than the rule of thumb on these scenarios, so these "
            "figures give no cost reason to take it."
        )
    cheaper = f"The optimised plan is expected to cost {musd(comparison.saving)} less"
    material = comparison.saving >= MATERIAL_SAVING_SHARE * comparison.baseline_cost
    threshold = f"{MATERIAL_SAVING_SHARE:.1%} of the rule of thumb's cost"
    # A throwaway book: only the verdicts are wanted here, and the matrix cites them in its own place.
    cells = evaluate_strategies(arts, ctx, ClaimBook())
    reasons = [*_verdict_trade_offs(cells), *check.shortfalls]
    if reasons:
        too_small = "" if material else f" The saving is also under {threshold}."
        return (
            f"{cheaper}, but {'; '.join(reasons)}, so the choice turns on whether that saving is worth "
            f"the lower service.{too_small}"
        )
    if not check.complete:
        return f"{cheaper}, but the two worst cases could not be compared, so these figures do not settle the choice."
    if not material:
        return f"{cheaper}, which is under {threshold} and too small to choose a plan on."

    sentence = (
        f"Of the two plans compared, take the optimised plan. It is expected to cost {musd(comparison.saving)} "
        f"less, which is at least {threshold}. Its expected service, its worst held-out year and its worst fitted "
        f"case are each no more than {SERVICE_MATERIALITY * 100:g} points below the rule of thumb's."
    )
    missed = [code for (code, _), cell in zip(REQUIREMENTS, cells[OPTIMISED], strict=True) if cell.verdict != "Y"]
    if missed:
        noun = "requirement" if len(missed) == 1 else "requirements"
        # The optimised plan's verdicts are no worse than the rule's here, so the rule misses these too.
        sentence += f" It still misses {noun} {joined(missed)}, as does the rule of thumb, set out below."
    return sentence


def bottom_line(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    plan = arts.plan
    scope = Scope(ctx.run_id, plan)
    held_out = has_held_out(plan)
    main = _compare(plan, held_out=held_out)
    cited = _cite_comparison(plan, scope, book, main, "out of sample" if held_out else "in sample")
    opening = "On weather years held out from the fit," if held_out else "In sample,"

    # The list items are built in page order so claim numbers read top to bottom.
    check = _check_service(plan, scope, book) if held_out else None
    items = [check.item if check else f"<li>The optimised plan is expected to serve {cited.served} of demand.</li>"]
    items.append(f"<li>{_peaking_sentence(plan, scope, book)}</li>")
    items.append(_service_target_item(plan, scope, book))
    items.append(_cost_of_target_item(plan, scope, book))
    if held_out:
        fitted = _compare(plan, held_out=False)
        within = _cite_comparison(plan, scope, book, fitted, "in sample")
        items.append(
            "<li>In sample, on the weather years the commitments were fitted to, which flatters the optimised "
            f"plan: it costs {within.optimised}, {within.saving_with_percent} {_direction(fitted)} than the rule "
            f"of thumb at {within.rule}, and serves {within.served} of demand.</li>"
        )
    items.append(_average_winter_item(plan, scope, book))
    item_list = "\n".join(item for item in items if item)

    return f"""<h2 id="bottom-line">Bottom line</h2>
<div class="card">
{analysis(_recommendation(arts, ctx, main, check))}
<p><strong>{opening} the optimised plan is expected to cost {cited.optimised}, {cited.saving_with_percent}
{_direction(main)} than the rule of thumb at {cited.rule}.</strong></p>
<ul>
{item_list}
</ul>
</div>"""


def _peaking_sentence(plan, scope: Scope, book: ClaimBook) -> str:
    months = _peaking_months(plan)
    count_cited = book.cite_artifact(
        scope, str(len(months)), text=f"Months that rely on peaking gas: {len(months)}", value=len(months),
        sql=scope.select("count(*)", "art_supply_plan", _peaking_filter()), recomputes=True,
    )
    count = f"The optimised plan relies on peaking gas in {count_cited} of {len(plan.by_month)} months"
    if not months:
        return f"{count}."
    listed = ", ".join(month_label(f"{m}-01") for m in months)
    named_cited = book.cite_artifact(
        scope, listed, text=f"Months that rely on peaking gas: {', '.join(months)}", value=", ".join(months),
        sql=scope.select(
            "string_agg(substr(CAST(month AS VARCHAR), 1, 7), ', ' ORDER BY month)",
            "art_supply_plan", _peaking_filter(),
        ),
        recomputes=True,
    )
    return f"{count}: {named_cited}."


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


TERM_LABELS = {
    "pipeline_capacity_mmcf": "Pipeline capacity, MMcf",
    "storage_capacity_mmcf": "Storage capacity, MMcf",
    "peaking_capacity_mmcf": "Peaking capacity, MMcf",
    "pipeline_min_take_fraction": "Pipeline minimum take, as a fraction of capacity",
    "storage_injection_fee_per_mcf": "Storage injection fee, $ per Mcf",
    "storage_withdrawal_fee_per_mcf": "Storage withdrawal fee, $ per Mcf",
    "peaking_price_multiple": "Peaking gas price, as a multiple",
    "peaking_standby_fee_musd": "Peaking standby fee, $M",
    "unserved_penalty_per_mcf": "Penalty for gas not served, $ per Mcf",
    "surplus_resale_fraction": "Resale of surplus gas, as a fraction",
}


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
        rows.append([esc(TERM_LABELS.get(name, name.replace("_", " "))), cited, filed])
    terms_table = table("Filed contract terms", ["Term", "Filed value", "Filed in"], rows, numeric=frozenset({1}))

    if ctx.variables:
        items = "\n".join(_variable_item(n, v, ctx, book) for n, v in sorted(ctx.variables.items()))
        variables_html = f"<ul>\n{items}\n</ul>"
    else:
        variables_html = "<p>No settings were changed for this run, so every step used its default.</p>"

    return f"""<h2 id="assumptions">Contract terms and settings</h2>
<h3>Filed contract terms</h3>
<p>Each value is cited to the page of the filed gas supply plan it was read from.</p>
{terms_table}
<h3>Settings of this run</h3>
{variables_html}"""


def _service_verdict(served: float) -> str:
    if served >= SERVICE_TARGET:
        return "Y"
    return "P" if served >= SERVICE_PARTIAL else "N"


@dataclass(frozen=True)
class WorstCase:
    served: float
    verdict: str
    cited: str  # html, with its citation


def _cite_worst_case(
    plan, scope: Scope, book: ClaimBook, strategy: str, *, shown: str | None = None,
) -> WorstCase | None:
    """The case R2 judges a strategy on; None when the run did not store it.

    ``shown`` overrides how the figure prints, to match a sentence that compares it with another.
    """
    if plan.surge_outcomes.empty:
        # A run that weighed no storm surge has one case per weather year.
        years = strategy_years(plan, strategy)
        if years.empty:
            return None
        lowest = float(years["served_fraction"].min())
        verdict = _service_verdict(lowest)
        cited = cite_lowest_year_served(plan, scope, book, strategy, verdict=verdict, shown=shown)
        return WorstCase(lowest, verdict, cited)
    lowest = lowest_case_served(plan, strategy)
    if lowest is None:
        return None
    verdict = _service_verdict(lowest)
    cited = cite_lowest_case_served(plan, scope, book, strategy, lowest, verdict=verdict, shown=shown)
    return WorstCase(lowest, verdict, cited)


def _worst_case_cell(plan, scope: Scope, book: ClaimBook, strategy: str) -> Cell:
    """The optimiser minimises expected cost, so nothing forces every weather year and storm to be served."""
    worst = _cite_worst_case(plan, scope, book, strategy)
    if worst is None:
        if plan.surge_outcomes.empty:
            return Cell("unknown", "no weather year outcomes are stored for this strategy")
        return Cell("unknown", "the run did not store this strategy's service under each storm surge")
    note = ""
    if worst.verdict != "Y" and not plan.surge_outcomes.empty:
        note = _capacity_limit_note(plan, scope, book, worst.served)
    return Cell(worst.verdict, worst.cited, note)


def _cite_ceiling(bound: BoundSummary, scope: Scope, book: ClaimBook) -> str:
    return book.cite_artifact(
        scope, service(bound.lowest_served_fraction), value=bound.lowest_served_fraction, recomputes=True,
        text=(
            "Highest served fraction any commitment could reach in the worst weather year and storm surge: "
            f"{bound.lowest_served_fraction:.4f}"
        ),
        sql=scope.select("min(capacity_bound_served_fraction)", SURGE_OUTCOMES_TABLE),
    )


def _cite_shortfall(bound: BoundSummary, scope: Scope, book: ClaimBook) -> str:
    return book.cite_artifact(
        scope, f"{bound.shortfall_mmcf:,.0f} MMcf", value=bound.shortfall_mmcf, recomputes=True,
        text=f"Most gas any case lacks to reach the service target, in MMcf: {bound.shortfall_mmcf:.1f}",
        sql=scope.select(f"max({shortfall_to_target_sql(SERVICE_TARGET)})", SURGE_OUTCOMES_TABLE),
    )


def _capacity_limit_note(plan, scope: Scope, book: ClaimBook, lowest: float) -> str:
    """Says so when no plan could have done better than this strategy's failing worst case."""
    bound = summarise_capacity_bound(plan.surge_outcomes, SERVICE_TARGET)
    if bound is None or bound.lowest_served_fraction >= SERVICE_TARGET or not bound.is_reached_by(lowest):
        return ""
    ceiling = _cite_ceiling(bound, scope, book)
    shortfall = _cite_shortfall(bound, scope, book)
    return (
        f"This is a capacity limit, not a planning choice: no commitment could serve more than {ceiling} "
        f"there. Reaching {SERVICE_TARGET:.0%} needs {shortfall} more gas in the months that run short"
        f"{_limits_clause(bound, scope, book)}."
    )


def limits_in_words(limits: str) -> str:
    """The resources at their limit, stored as "a, b, c", as a sentence lists them: "a, b and c"."""
    return joined(limits.split(", "))


def at_limit_clause(limits: str, shown: str) -> str:
    """What the capacity probe shows: a little more of each listed resource serves more gas.

    Not that one resource alone could close the whole shortfall: storage, for one, also runs out of gas.
    """
    if "," in limits:
        return f"; in that case {shown} are all at their limits, and more of any of them would serve more"
    return f"; in that case {shown} is at its limit, and more of it would serve more"


def _limits_clause(bound, scope: Scope, book: ClaimBook) -> str:
    if not bound.limits:
        return ""
    of_shortest_case = scope.rows("capacity_bound_limits AS value", SURGE_OUTCOMES_TABLE)
    sql = f"{of_shortest_case}\nORDER BY {shortfall_to_target_sql(SERVICE_TARGET)} DESC\nLIMIT 1"
    limits = book.cite_artifact(
        scope, limits_in_words(bound.limits), value=bound.limits, sql=sql,
        text=f"Resources at their limit in that case: {bound.limits}",
    )
    return at_limit_clause(bound.limits, limits)


def evaluate_strategies(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> dict[str, list[Cell]]:
    """One cell per requirement for each strategy. Safe to call twice: repeated claims are the same claims."""
    plan = arts.plan
    scope = Scope(ctx.run_id, plan)
    cells: dict[str, list[Cell]] = {}
    for name in (OPTIMISED, RULE_OF_THUMB):
        title = STRATEGY_TITLES[name]
        judged = _judged(plan, name)
        served = float(strategy_row(plan, judged)["served_fraction"])
        verdict = _service_verdict(served)
        service_cell = Cell(verdict, cite_strategy_figure(
            book, scope, service(served), strategy=judged, column="served_fraction", value=served, verdict=verdict,
            text=f"{title}: expected served fraction {served:.4f} against the 98% requirement",
        ))
        cells[name] = [service_cell]

    for name in (OPTIMISED, RULE_OF_THUMB):
        cells[name].append(_worst_case_cell(plan, scope, book, name))

    comparison = _compare(plan, held_out=has_held_out(plan))
    saving = comparison.saving
    cost = "Y" if saving >= -1e-9 else "N"
    shown = f"{musd(abs(saving))} {'below' if saving >= 0 else 'above'}"
    cells[OPTIMISED].append(Cell(cost, book.cite_artifact(
        scope, shown, text=f"Optimised plan: expected cost below the rule of thumb by, in $M: {saving:.2f}",
        value=saving, verdict=cost, sql=cost_gap_sql(scope, comparison), recomputes=True,
    )))
    cells[RULE_OF_THUMB].append(Cell("Y", "the reference strategy"))
    return cells


def requirement_matrix(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    cells = evaluate_strategies(arts, ctx, book)
    rows = []
    shared_notes = []
    for index, (code, title) in enumerate(REQUIREMENTS):
        compared = [cells[name][index] for name in (OPTIMISED, RULE_OF_THUMB)]
        notes = [cell.note for cell in compared]
        # A note both strategies earn is said once, under the table.
        shared = bool(notes[0]) and notes[0] == notes[1]
        if shared:
            shared_notes.append(f"<p><strong>{code}, both plans.</strong> {notes[0]}</p>")
        row = [f"<strong>{code}</strong> {esc(title)}"]
        for cell in compared:
            own_note = f"<br>{cell.note}" if cell.note and not shared else ""
            row.append(f"{tag(cell.verdict)}<br>{cell.detail}{own_note}")
        rows.append(row)
    basis = (
        "R1 and R3 are judged on weather years held out from the fit." if has_held_out(arts.plan)
        else "Every requirement is judged in sample: the run stored no held-out weather years."
    )
    matrix = table(
        "Each requirement for each plan", ["Requirement", *STRATEGY_TITLES.values()], rows,
        centered=frozenset({1, 2}),
    )
    return "\n".join([
        f"""<h2 id="matrix">Requirements check</h2>
<p>{tag("Y")} means the requirement is met, {tag("P")} means short of the service target by three points or less,
{tag("N")} means it is not met and {tag("unknown")} means the run did not store what is needed to check it.
{basis}</p>
{matrix}""",
        *shared_notes,
    ])



def _codes_with(cells: list[Cell], verdict: str) -> list[str]:
    return [code for (code, _), cell in zip(REQUIREMENTS, cells, strict=True) if cell.verdict == verdict]


def _partial_summary(cells: list[Cell]) -> str:
    """A strategy that fails nothing outright: which requirements it misses narrowly, could not be checked, or meets."""
    parts = []
    if narrow := _codes_with(cells, "P"):
        parts.append(f"misses {joined(narrow)} by less than three points")
    if unknown := _codes_with(cells, "unknown"):
        parts.append(f"{joined(unknown)} could not be checked")
    if met := _codes_with(cells, "Y"):
        parts.append(f"meets {joined(met)}")
    summary = "; ".join(parts)
    return summary[0].upper() + summary[1:] + "."


def _verdict_summary(cells: list[Cell]) -> str:
    verdicts = {c.verdict for c in cells}
    if "N" in verdicts:
        return "N"
    return "Y" if verdicts == {"Y"} else "P"


def _card_figures(plan, scope: Scope, book: ClaimBook, strategy: str) -> list[str]:
    """A strategy's cost and service, out of sample first where the plan holds it."""
    title = STRATEGY_TITLES[strategy].lower()
    samples = [(strategy, "in sample")]
    if has_held_out(plan):
        samples.insert(0, (HELD_OUT_NAMES[strategy], "out of sample"))
    figures = []
    for name, sample in samples:
        row = strategy_row(plan, name)
        cost, served = float(row["expected_cost_musd"]), float(row["served_fraction"])
        cost_cited = cite_strategy_figure(
            book, scope, musd(cost), strategy=name, column="expected_cost_musd", value=cost,
            text=f"Expected cost of the {title} {sample}, in $M: {cost:.2f}",
        )
        served_cited = cite_strategy_figure(
            book, scope, service(served), strategy=name, column="served_fraction", value=served,
            text=f"Expected served fraction of the {title} {sample}: {served:.4f}",
        )
        figures.append(f"Expected cost, {sample}: {cost_cited}")
        figures.append(f"Share of demand served, {sample}: {served_cited}")
    return figures


def _costliest_year(plan, scope: Scope, book: ClaimBook, strategy: str) -> str:
    worst = float(strategy_years(plan, strategy)["total_cost_musd"].max())
    cited = book.cite_artifact(
        scope, musd(worst), value=worst, recomputes=True,
        text=(
            f"Cost of the {STRATEGY_TITLES[strategy].lower()} in its costliest weather year, averaged over "
            f"surge states, in $M: {worst:.2f}"
        ),
        sql=scope.select("max(total_cost_musd)", STRATEGY_OUTCOMES_TABLE, _of_strategy(strategy)),
    )
    return f"Costliest weather year, averaged over surge states: {cited}"


def candidates(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    plan = arts.plan
    scope = Scope(ctx.run_id, plan)
    cells = evaluate_strategies(arts, ctx, book)
    cards = []
    for name in (OPTIMISED, RULE_OF_THUMB):
        meta = _card_figures(plan, scope, book, name)
        meta.append(_costliest_year(plan, scope, book, name))
        verdict = _verdict_summary(cells[name])
        if verdict == "Y":
            summary = "Meets every requirement."
        elif verdict == "N":
            summary = f"Fails {', '.join(_codes_with(cells[name], 'N'))}."
        else:
            summary = _partial_summary(cells[name])
        meta_html = "".join(f"<div>{item}</div>" for item in meta)
        cards.append(f"""<div class="card" id="strategy-{esc(name)}">
<h3>{esc(STRATEGY_TITLES[name])} {tag(verdict)}</h3>
<div class="meta">{meta_html}</div>
<div class="verdict"><strong>Verdict:</strong> {esc(summary)}</div>
</div>""")
    return '<h2 id="candidates">The two plans</h2>\n' + "\n".join(cards)
