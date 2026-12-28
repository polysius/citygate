from __future__ import annotations

import dataclasses
import itertools
import math
import re
from datetime import date

import pandas as pd
import pytest
from bs4 import BeautifulSoup

from citygate.core.contracts import Brief
from citygate.graph.model import NodeRegistry
from citygate.graph.testing import run_node
from citygate.report import BriefContext, default_source_provenance, render_brief
from citygate.report.nodes import ARTIFACT_PINS, register
from tests.report.builders import (
    MONTHS,
    make_artifacts,
    make_break_even,
    make_capacity,
    make_findings,
    make_forecast,
    make_plan,
    make_service_target,
)
from tests.report.claim_checks import assert_claims_hold
from tests.report.conftest import save_all
from tests.timing import stopwatch


def parse(html: str) -> BeautifulSoup:
    return BeautifulSoup(html, "lxml")


def reading_text(element) -> str:
    """The text a reader sees, without the bracketed source markers, with spacing around tags tidied."""
    copy = BeautifulSoup(str(element), "lxml")
    for marker in copy.select("a.src"):
        marker.decompose()
    text = " ".join(copy.get_text(" ").split())
    return re.sub(r"\s+([,.;:)])", r"\1", text).replace("( ", "(")


def section_text(soup: BeautifulSoup, anchor: str) -> str:
    heading = soup.find(id=anchor)
    parts = []
    for sibling in heading.find_next_siblings():
        if sibling.name == "h2":
            break
        parts.append(reading_text(sibling))
    return " ".join(parts)


@pytest.fixture
def rendered(artifacts, brief_context):
    html, claims = render_brief(artifacts, brief_context)
    return html, claims, parse(html)


def test_page_is_self_contained_and_every_source_link_resolves(rendered):
    html, claims, soup = rendered
    assert soup.find("script") is None
    assert "prefers-color-scheme" in html and 'data-theme="dark"' in html
    appendix_ids = {li["id"] for li in soup.select("ol.evidence > li")}
    links = soup.select("a.src")
    assert links
    assert {a["href"].lstrip("#") for a in links} <= appendix_ids
    assert len(appendix_ids) == len(claims)
    assert set(Brief.COLUMNS) <= set(claims.columns)
    assert set(claims["claim_id"]) == appendix_ids
    assert set(claims["source_kind"]) <= {"artifact", "document", "sql"}


def test_sections_come_in_the_stated_order(rendered):
    _, _, soup = rendered
    anchors = [h["id"] for h in soup.find_all("h2")]
    assert anchors == [
        "bottom-line", "since-previous", "reading", "matrix", "candidates", "flood", "maintenance", "changes",
        "forecast",
        "assumptions", "variance", "quality", "evidence", "method",
    ]


def test_analysis_sentences_are_marked_and_not_claims(rendered):
    _, claims, soup = rendered
    analyses = soup.select("p.analysis")
    assert analyses
    assert all(p.get_text().startswith("My analysis:") for p in analyses)
    assert all(not p.select("a.src") for p in analyses)
    assert not claims["text"].str.startswith("My analysis").any()


def evidence_entries(soup: BeautifulSoup) -> list:
    return soup.select("ol.evidence > li")


def test_every_claim_sql_reproduces_the_claimed_value(rendered, run):
    _, _, soup = rendered
    checked = 0
    for entry in evidence_entries(soup):
        code = entry.select_one("pre.sql code")
        if code is None:
            continue  # a value only the artifact object holds
        result = run.warehouse.query(code.get_text())
        assert list(result.columns) == ["value"] and len(result) == 1, entry["id"]
        actual, claimed = result["value"].iloc[0], entry["data-value"]
        try:
            assert math.isclose(float(actual), float(claimed), rel_tol=1e-9, abs_tol=1e-9), (entry["id"], actual)
        except ValueError:
            assert str(actual) == claimed, entry["id"]
        checked += 1
    assert checked >= 60


def test_each_claim_stored_in_the_warehouse_carries_a_query_that_returns_its_value(run):
    built = make_artifacts()
    save_all(run, built)
    registry = NodeRegistry()
    register(registry)
    run_node(registry.find("report.brief"), run, inputs={name: getattr(built, name) for name, _ in ARTIFACT_PINS})
    assert_claims_hold(run.warehouse, run.warehouse.query("SELECT * FROM art_brief_claims"))


def test_every_artifact_claim_has_a_query(rendered):
    _, claims, soup = rendered
    artifact_claims = set(claims.loc[claims["source_kind"] == "artifact", "claim_id"])
    without = [e.get("id") for e in evidence_entries(soup) if e.select_one("pre.sql") is None]
    assert not artifact_claims.intersection(without)


def claim_method(claims, starting: str) -> set[str]:
    return set(claims.loc[claims["text"].str.startswith(starting), "method"])


@pytest.mark.parametrize(
    "starting", ["Expected cost of the optimised plan", "Expected served fraction of the optimised plan"],
)
def test_every_strategy_figure_is_recomputed_from_its_weather_year_outcomes(rendered, starting):
    _, claims, _ = rendered
    figures = claims[claims["text"].str.startswith(starting.replace("optimised plan", ""))]
    assert figures["text"].str.contains("rule of thumb").any()
    assert figures["text"].str.contains("out of sample").any()
    assert set(figures["method"]) == {"recomputes"}
    assert all("art_plan_strategy_outcomes" in sql for sql in figures["sql"])


def test_the_cost_of_planning_for_an_average_winter_is_cited_from_the_stored_table(rendered):
    page, claims, _ = rendered
    claim = claims[claims["text"].str.startswith("Extra expected cost of planning for an average winter")]

    assert float(claim["expected_value"].iloc[0]) == pytest.approx(4.25)
    assert "art_weather_information" in claim["sql"].iloc[0]
    assert "a year more than the optimised plan" in " ".join(page.split())


def test_every_saving_is_recomputed_from_both_strategies_weather_years(rendered):
    _, claims, _ = rendered
    savings = claims[claims["text"].str.startswith("Saving ")]
    assert set(savings["method"]) == {"recomputes"}
    assert not savings["sql"].str.contains("FROM art_plan_strategies").any()


@pytest.mark.parametrize("title", ["earliest month", "latest month", "usual date"])
def test_overhaul_windows_are_recomputed_from_the_maintenance_jobs(rendered, title):
    _, claims, _ = rendered
    windows = claims[claims["text"].str.contains(f"{title} of the overhaul")]
    assert set(windows["method"]) == {"recomputes"}
    assert all("art_maintenance_jobs" in sql for sql in windows["sql"])


def test_the_chosen_month_of_an_overhaul_is_read_as_the_plan_stored_it(rendered):
    _, claims, _ = rendered
    assert set(claims.loc[claims["text"].str.contains("chosen month of"), "method"]) == {"reads"}


def test_the_usual_month_query_follows_the_job_not_the_schedule(run, brief_context):
    capacity = make_capacity()
    capacity.maintenance.loc[0, "rule_start_day"] = 0  # the first plan month, while the schedule says March
    built = make_artifacts(capacity=capacity)
    save_all(run, built)
    _, claims = render_brief(built, brief_context)
    sql = claims.loc[claims["text"].str.startswith("CS-A-2: usual date"), "sql"].iloc[0]
    assert run.warehouse.query(sql)["value"].iloc[0] == "2026-11-01"


def test_the_reader_is_told_up_front_how_many_claims_are_recomputed(rendered):
    _, claims, soup = rendered
    how_to_read = soup.select_one("div.note").get_text(" ")
    recomputed = int((claims["method"] == "recomputes").sum())
    assert f"{recomputed} of the {len(claims)} claims" in " ".join(how_to_read.split())


def test_the_drift_figure_is_described_as_weather_drift_not_send_out(rendered):
    _, claims, soup = rendered
    drift = claims.loc[claims["text"].str.startswith("Population stability index"), "text"].iloc[0]
    assert "heating degree days" in drift and "send-out" not in drift
    text = section_text(soup, "forecast")
    assert "heating degree days" in text and "recent send-out" not in text


def test_each_appendix_entry_says_whether_its_query_computes_or_reads(rendered):
    _, claims, soup = rendered
    assert set(claims["method"]) == {"recomputes", "reads"}
    wording = {"recomputes": "computes the figure from rows", "reads": "reads the figure as the run stored it"}
    for claim in claims.itertuples():
        assert wording[claim.method] in soup.find(id=claim.claim_id).get_text()
    assert claim_method(claims, "Filed contract term") == {"reads"}
    assert claim_method(claims, "Variable ") == {"reads"}
    page_text = " ".join(soup.get_text(" ").split())
    recomputed = int((claims["method"] == "recomputes").sum())
    assert f"{recomputed} of the {len(claims)} claims" in page_text
    assert "reproduces" not in page_text


@pytest.mark.parametrize(
    ("optimised_cost", "served", "recommendation"),
    [
        (120.5, 0.985, "take the optimised plan"),
        (130.0, 0.985, "no cost reason to take it"),
        (120.5, 0.90, "whether that saving is worth the lower service"),
    ],
)
def test_the_bottom_line_recommends_only_what_the_figures_support(
    brief_context, optimised_cost, served, recommendation,
):
    plan = make_plan(optimised_cost=optimised_cost, served=served)
    soup = parse(render_brief(make_artifacts(plan=plan), brief_context)[0])
    first = soup.find(id="bottom-line").find_next("div", class_="card").find("p")

    assert recommendation in reading_text(first)


def set_held_out_service(plan, strategy: str, *, expected: float, worst_year: float) -> None:
    """Give a strategy's held-out years a chosen mean and lowest served fraction."""
    name = f"{strategy}_out_of_sample"
    plan.strategies.loc[plan.strategies["strategy"] == name, "served_fraction"] = expected
    years = plan.strategy_outcomes.index[plan.strategy_outcomes["strategy"] == name]
    others = (len(years) * expected - worst_year) / (len(years) - 1)
    plan.strategy_outcomes.loc[years, "served_fraction"] = [others] * (len(years) - 1) + [worst_year]


def recommendation_of(run, brief_context, plan) -> str:
    """The bottom line's verdict, after checking that every claim of the brief returns its value."""
    built = make_artifacts(plan=plan)
    save_all(run, built)
    html, claims = render_brief(built, brief_context)
    assert_claims_hold(run.warehouse, claims)
    return reading_text(parse(html).find(id="bottom-line").find_next("div", class_="card").select_one("p.analysis"))


def plan_with_held_out(
    *, optimised_cost: float = 118.5, optimised: tuple[float, float] = (0.99, 0.98),
    rule: tuple[float, float] = (0.98, 0.97),
):
    """Held-out costs are ``optimised_cost + 2`` against 125.5; service is (expected, worst year)."""
    plan = make_plan(optimised_cost=optimised_cost)
    set_held_out_service(plan, "optimised", expected=optimised[0], worst_year=optimised[1])
    set_held_out_service(plan, "rule_of_thumb", expected=rule[0], worst_year=rule[1])
    return plan


@pytest.mark.parametrize(
    ("optimised", "rule", "misses"),
    [
        ((0.99, 0.98), (0.98, 0.97), "requirement R2"),
        # Less service than the rule of thumb, under the threshold, and both miss R1.
        ((0.9796, 0.9697), (0.9799, 0.9700), "requirements R1 and R2"),
    ],
)
def test_a_material_held_out_saving_with_no_less_service_is_recommended(run, brief_context, optimised, rule, misses):
    text = recommendation_of(run, brief_context, plan_with_held_out(optimised=optimised, rule=rule))

    assert "take the optimised plan" in text
    assert "$5.00M less" in text
    assert f"It still misses {misses}, as does the rule of thumb, set out below." in text


def test_a_cheaper_plan_that_serves_less_within_the_same_verdicts_is_not_recommended(run, brief_context):
    plan = plan_with_held_out(optimised_cost=123.4, optimised=(0.974, 0.952), rule=(0.979, 0.979))
    text = recommendation_of(run, brief_context, plan)

    assert "take the optimised plan" not in text
    assert "$0.10M less" in text
    assert "expected to serve 97.4% of demand against the rule of thumb's 97.9%" in text
    assert "worst held-out weather year serves 95.2% against the rule of thumb's 97.9%" in text
    assert "The saving is also under 0.5%" in text


def test_a_worse_worst_year_alone_stops_the_recommendation(run, brief_context):
    plan = plan_with_held_out(optimised=(0.979, 0.960), rule=(0.979, 0.975))
    text = recommendation_of(run, brief_context, plan)

    assert "take the optimised plan" not in text
    assert "worst held-out weather year serves 96.0% against the rule of thumb's 97.5%" in text
    assert "expected to serve" not in text


def test_a_worse_worst_case_under_a_storm_stops_the_recommendation(run, brief_context):
    plan = plan_with_held_out()
    stormy_coldest_case(plan, 0.90, bound=0.99)
    text = recommendation_of(run, brief_context, plan)

    assert "take the optimised plan" not in text
    assert "worst case in the years it was fitted to serves 90.0% against" in text


def test_a_gap_that_one_decimal_would_hide_is_printed_with_two(run, brief_context):
    plan = plan_with_held_out(optimised=(0.99, 0.97256), rule=(0.98, 0.97344))

    assert "serves 97.26% against the rule of thumb's 97.34%" in recommendation_of(run, brief_context, plan)


def test_a_plan_that_misses_requirements_the_rule_of_thumb_meets_is_not_recommended(run, brief_context):
    # Every service gap is under the materiality threshold, but each one straddles the target.
    plan = plan_with_held_out(optimised=(0.9797, 0.9700), rule=(0.9801, 0.9700))
    stormy_coldest_case(plan, 0.9797, bound=0.99)
    plan.surge_outcomes["served_fraction"] = plan.surge_outcomes["served_fraction"].clip(lower=0.9797)
    plan.strategies.loc[plan.strategies["strategy"] == "rule_of_thumb", "lowest_served_fraction"] = 0.9800

    text = recommendation_of(run, brief_context, plan)
    soup = parse(render_brief(make_artifacts(plan=plan), brief_context)[0])
    bullet = reading_text(soup.find(id="bottom-line").find_next("div", class_="card").find("li"))

    assert "take the optimised plan" not in text
    assert "$5.00M less, but the rule of thumb meets R1 and R2 and the optimised plan does not" in text
    assert "whether that saving is worth the lower service" in text
    assert "optimised plan serves 97.97% and the rule of thumb 98.0%" in bullet


def test_a_plan_further_from_a_requirement_both_miss_is_not_recommended(run, brief_context):
    # Optimised misses R1 by more than three points, the rule of thumb by less.
    plan = plan_with_held_out(optimised=(0.9498, 0.9400), rule=(0.9501, 0.9400))

    text = recommendation_of(run, brief_context, plan)

    assert "take the optimised plan" not in text
    assert "the rule of thumb comes nearer R1 than the optimised plan" in text


def test_the_service_bullet_shows_the_fitted_gap_the_recommendation_reports(run, brief_context):
    plan = plan_with_held_out()
    stormy_coldest_case(plan, 0.97256, bound=0.99)
    plan.strategies.loc[plan.strategies["strategy"] == "rule_of_thumb", "lowest_served_fraction"] = 0.97344

    text = recommendation_of(run, brief_context, plan)
    soup = parse(render_brief(make_artifacts(plan=plan), brief_context)[0])
    bullet = reading_text(soup.find(id="bottom-line").find_next("div", class_="card").find("li"))

    assert "serves 97.26% against the rule of thumb's 97.34%" in text
    assert "optimised plan serves 97.26% and the rule of thumb 97.34%" in bullet


def test_a_saving_under_the_threshold_is_not_recommended(run, brief_context):
    # Held out, 125.0 against 125.5 is a saving of 0.4%.
    text = recommendation_of(run, brief_context, plan_with_held_out(optimised_cost=123.0))

    assert "take the optimised plan" not in text
    assert "$0.50M less, which is under 0.5% of the rule of thumb's cost" in text


def test_an_in_sample_saving_is_not_recommended(run, brief_context):
    plan = make_plan(optimised_cost=125.99, served=0.985, held_out=False)
    text = recommendation_of(run, brief_context, plan)

    assert "take the optimised plan" not in text
    assert "cannot cost more than the rule of thumb by construction" in text


def test_each_source_marker_shows_the_number_of_its_appendix_entry(rendered):
    _, _, soup = rendered
    assert all(link["href"] == f"#c{link.get_text()}" for link in soup.select("a.src"))


def test_headings_never_skip_a_level(rendered):
    _, _, soup = rendered
    levels = [int(h.name[1]) for h in soup.find_all(["h1", "h2", "h3", "h4"])]
    assert all(later - earlier <= 1 for earlier, later in itertools.pairwise(levels))


def test_every_table_has_column_and_row_headers(rendered):
    _, _, soup = rendered
    for data_table in soup.find_all("table"):
        assert data_table.find("caption")
        assert data_table.select("thead th[scope=col]")
        assert all(row.find(["th", "td"]).get("scope") == "row" for row in data_table.select("tbody tr"))


def test_terms_cite_their_document_pages(rendered):
    _, claims, soup = rendered
    documents = claims[claims["source_kind"] == "document"]
    assert len(documents) == 9
    assert set(documents["source_ref"]) >= {"gas-supply-plan:p3", "gas-supply-plan:p4"}
    assert "gas-supply-plan, page 3" in soup.find(id="assumptions").find_next("table").get_text()


def test_variables_of_the_run_appear_with_their_values(rendered):
    _, _, soup = rendered
    text = section_text(soup, "assumptions")
    assert "storm_surge_m" in text and "uptake_scale" in text and "1.25" in text


def headline(soup: BeautifulSoup) -> str:
    card = soup.find(id="bottom-line").find_next("div", class_="card")
    return reading_text(card.select_one("p:not(.analysis) > strong"))


def test_bottom_line_headlines_the_out_of_sample_saving_and_labels_the_in_sample_one(rendered):
    _, _, soup = rendered
    assert headline(soup).startswith("On weather years held out from the fit,")
    for figure in ("$120.50M", "$5.00M", "4.0%", "$125.50M"):
        assert figure in headline(soup)
    text = section_text(soup, "bottom-line")
    assert "98.5%" in text
    in_sample = text[text.index("In sample"):]
    for figure in ("$118.50M", "$7.50M", "6.0%", "$126.00M", "99.1%"):
        assert figure in in_sample
    assert "3 of 12 months" in text and "Jan 2027" in text


def test_a_plan_without_held_out_years_headlines_the_in_sample_saving_as_such(brief_context):
    soup = parse(render_brief(make_artifacts(plan=make_plan(held_out=False)), brief_context)[0])
    assert headline(soup).startswith("In sample,")
    assert "$7.50M" in headline(soup)
    assert "held out" not in section_text(soup, "bottom-line")


def test_requirements_are_judged_on_the_out_of_sample_figures(brief_context):
    plan = make_plan()
    held_out_optimised = plan.strategies["strategy"] == "optimised_out_of_sample"
    plan.strategies.loc[held_out_optimised, ["expected_cost_musd", "served_fraction"]] = [140.0, 0.90]
    soup = parse(render_brief(make_artifacts(plan=plan), brief_context)[0])
    card = soup.find(id="strategy-optimised")
    assert "Fails R1, R3" in card.get_text()


def test_the_peaking_count_is_stated_out_of_the_months_in_the_plan(brief_context):
    plan = make_plan()
    ten_months = dataclasses.replace(plan, by_month=plan.by_month.head(10))
    soup = parse(render_brief(make_artifacts(plan=ten_months), brief_context)[0])
    assert "3 of 10 months" in section_text(soup, "bottom-line")


def test_requirement_matrix_marks_each_cell(rendered):
    _, claims, soup = rendered
    rows = soup.find(id="matrix").find_next("div", class_="table-wrap").select("tbody tr")
    cells = [[td.select_one("span.tag").get_text() if td.select_one("span.tag") else None
              for td in row.find_all("td")] for row in rows]
    assert cells == [["Met", "Near miss"], ["Near miss", "Missed"], ["Met", "Met"]]
    assert set(claims["verdict"]) >= {"Y", "P"}


def test_a_card_with_a_narrow_miss_says_which_requirement_it_misses(rendered):
    _, _, soup = rendered
    card = soup.find(id="strategy-optimised").get_text()

    assert "Misses R2 by less than three points; meets R1 and R3." in card
    assert "Meets the requirements" not in card


def test_a_failing_requirement_turns_the_card_to_N(artifacts, run, brief_context):
    worse = make_artifacts(plan=make_plan(optimised_cost=130.0, served=0.90))
    html, _ = render_brief(worse, brief_context)
    soup = parse(html)
    card = soup.find(id="strategy-optimised")
    assert card.select_one("h3 .tag").get_text() == "Missed"
    assert "Fails R1, R2, R3" in card.get_text()


def test_one_badly_served_storm_fails_r2_though_the_year_average_passes(brief_context):
    plan = make_plan()
    stormy_coldest = plan.surge_outcomes.query("surge_m == 3.0 and weather_year == 2021").index
    plan.surge_outcomes.loc[stormy_coldest, "served_fraction"] = 0.90
    soup = parse(render_brief(make_artifacts(plan=plan), brief_context)[0])
    card = soup.find(id="strategy-optimised")
    assert card.select_one("h3 .tag").get_text() == "Missed"
    assert "Fails R2" in card.get_text()


def test_a_worst_case_just_under_the_target_does_not_print_as_the_target(brief_context):
    plan = make_plan()
    # Every case is served in full but the 3 m surge in the coldest year.
    plan.surge_outcomes["served_fraction"] = 1.0
    stormy_coldest = plan.surge_outcomes.query("surge_m == 3.0 and weather_year == 2021").index
    plan.surge_outcomes.loc[stormy_coldest, "served_fraction"] = 0.97963
    soup = parse(render_brief(make_artifacts(plan=plan), brief_context)[0])
    rows = soup.find(id="matrix").find_next("div", class_="table-wrap").select("tbody tr")
    r2_optimised = rows[1].find_all("td")[0].get_text()
    assert "97.96%" in r2_optimised and "98.0%" not in r2_optimised
    assert "97.96% of demand" in section_text(soup, "flood")


def test_r2_is_unknown_for_a_strategy_whose_worst_case_the_run_did_not_store(brief_context):
    plan = make_plan()
    plan = dataclasses.replace(plan, strategies=plan.strategies.drop(columns="lowest_served_fraction"))
    soup = parse(render_brief(make_artifacts(plan=plan), brief_context)[0])
    rows = soup.find(id="matrix").find_next("div", class_="table-wrap").select("tbody tr")
    r2_rule = rows[1].find_all("td")[1]
    assert r2_rule.select_one("span.tag").get_text() == "Unknown"


def stormy_coldest_case(plan, served: float, *, bound: float) -> None:
    """Make the 3 m surge in the coldest year the worst case, with this ceiling on its service."""
    case = plan.surge_outcomes.query("surge_m == 3.0 and weather_year == 2021").index
    plan.surge_outcomes.loc[case, "served_fraction"] = served
    plan.surge_outcomes.loc[case, "capacity_bound_served_fraction"] = bound
    plan.surge_outcomes.loc[case, "capacity_bound_unserved_mmcf"] = (1 - bound) * 20_000.0


def r2_of_the_optimised_plan(plan, brief_context) -> str:
    soup = parse(render_brief(make_artifacts(plan=plan), brief_context)[0])
    rows = soup.find(id="matrix").find_next("div", class_="table-wrap").select("tbody tr")
    return " ".join(rows[1].find_all("td")[0].get_text().split())


def test_r2_says_a_worst_case_at_the_ceiling_is_a_capacity_limit(brief_context):
    plan = make_plan()
    stormy_coldest_case(plan, 0.95, bound=0.95)

    detail = r2_of_the_optimised_plan(plan, brief_context)

    assert "capacity limit, not a planning choice" in detail
    # 1000 MMcf unserved of 20,000, against the 400 the target allows.
    assert "600 MMcf" in detail
    assert "pipeline and peaking" in detail


def test_r2_does_not_blame_capacity_when_the_plan_is_below_the_ceiling(brief_context):
    plan = make_plan()
    stormy_coldest_case(plan, 0.95, bound=0.96)

    assert "capacity limit" not in r2_of_the_optimised_plan(plan, brief_context)


def test_r2_renders_for_a_run_without_stored_ceilings(brief_context):
    plan = make_plan()
    stormy_coldest_case(plan, 0.95, bound=0.95)
    plan = dataclasses.replace(plan, surge_outcomes=plan.surge_outcomes.drop(columns=[
        "capacity_bound_served_fraction", "capacity_bound_unserved_mmcf", "capacity_bound_limits",
    ]))

    assert "capacity limit" not in r2_of_the_optimised_plan(plan, brief_context)


def bottom_line_r2(run, brief_context, plan) -> str:
    """The bottom line's sentence about R2, after checking that every claim of the brief returns its value."""
    built = make_artifacts(plan=plan)
    save_all(run, built)
    html, claims = render_brief(built, brief_context)
    assert_claims_hold(run.warehouse, claims)
    assert not claims.duplicated(["source_ref", "sql", "verdict"]).any()
    items = parse(html).find(id="bottom-line").find_next("div", class_="card").select("li")
    matching = [reading_text(item) for item in items if "R2 (" in item.get_text()]
    assert len(matching) <= 1
    return matching[0] if matching else ""


def cost_of_target_sentence(run, brief_context, plan) -> str:
    """The bottom line's item on what meeting R2 costs, after checking that every claim returns its value."""
    built = make_artifacts(plan=plan)
    save_all(run, built)
    html, claims = render_brief(built, brief_context)
    assert_claims_hold(run.warehouse, claims)
    items = parse(html).find(id="bottom-line").find_next("div", class_="card").select("li")
    matching = [reading_text(item) for item in items if "contract" in item.get_text()]
    assert len(matching) <= 1
    return matching[0] if matching else ""


def plan_missing_r2_below_the_ceiling():
    plan = make_plan()
    stormy_coldest_case(plan, 0.95, bound=0.99)
    plan.site_protection.loc[plan.site_protection["asset_id"] == "LNG-A", "lowest_served_fraction"] = 0.9882
    return plan


def test_the_bottom_line_prices_r2_and_what_protection_is_worth_under_it(run, brief_context):
    sentence = cost_of_target_sentence(run, brief_context, plan_missing_r2_below_the_ceiling())

    assert "Meeting R2 through the plan's own commitments, within today's contracts, would cost $1.20M a year more" in (
        sentence
    )
    assert "protecting LNG-A meets it and saves $0.30M" in sentence
    assert "worth up to $1.00M a year to the plan under R2" in sentence
    assert "could bias it either way" in sentence


def with_unprotected_status(plan, status: str):
    """The plan with a service target study in which nothing protected gives a plan meeting R2."""
    study = make_service_target(plan.expected_cost_musd, unprotected_met=False)
    study.loc[study["asset_id"] == "no site", "status"] = status
    return dataclasses.replace(plan, service_target=study)


def test_the_bottom_line_names_the_protection_the_study_finds_when_the_r2_item_names_none(run, brief_context):
    # Below its ceiling the R2 item names no protection, though the study finds LNG-A meets R2.
    plan = with_unprotected_status(plan_missing_r2_below_the_ceiling(), "ceiling_short")

    sentence = cost_of_target_sentence(run, brief_context, plan)

    assert sentence.startswith(
        "With LNG-A protected, the cheapest plan that meets R2 within today's contracts is expected to cost $0.20M "
        "a year more than today's optimised plan, not counting the cost of the protection."
    )


def test_the_bottom_line_does_not_name_a_protection_the_r2_item_already_named(run, brief_context):
    plan = plan_missing_r2_at_the_ceiling(protected_lowest={"LNG-A": 0.985})
    plan = with_unprotected_status(plan, "ceiling_short")

    assert "Protecting LNG-A from flood would meet it" in bottom_line_r2(run, brief_context, plan)
    assert cost_of_target_sentence(run, brief_context, plan) == ""


def test_the_bottom_line_says_no_one_plan_meets_r2_when_each_case_alone_could(run, brief_context):
    plan = with_unprotected_status(plan_missing_r2_below_the_ceiling(), "infeasible")

    sentence = cost_of_target_sentence(run, brief_context, plan)

    assert sentence.startswith("Even so, no one plan within today's contracts meets R2 in every case")
    assert "With LNG-A protected" in sentence


def test_the_bottom_line_does_not_word_an_undecided_study_as_a_miss(run, brief_context):
    plan = with_unprotected_status(plan_missing_r2_below_the_ceiling(), "solver could not tell")

    sentence = cost_of_target_sentence(run, brief_context, plan)

    assert sentence.startswith("The solver ran out of time before it could tell")
    assert "no one plan" not in sentence


def test_a_cheaper_plan_meeting_r2_is_worded_as_costing_less(run, brief_context):
    plan = plan_missing_r2_below_the_ceiling()
    study = make_service_target(plan.expected_cost_musd)
    study.loc[study["asset_id"] == "no site", ["expected_cost_musd", "added_cost_musd"]] = (
        plan.expected_cost_musd - 0.5, -0.5,
    )
    plan = dataclasses.replace(plan, service_target=study)

    assert "would cost $0.50M a year less" in cost_of_target_sentence(run, brief_context, plan)


def test_the_bottom_line_states_no_price_for_a_target_the_plan_already_meets(run, brief_context):
    plan = make_plan()
    plan.surge_outcomes["served_fraction"] = 0.99

    assert cost_of_target_sentence(run, brief_context, plan) == ""


def test_the_bottom_line_says_how_small_a_move_would_let_one_plan_meet_r2(run, brief_context):
    plan = dataclasses.replace(plan_missing_r2_below_the_ceiling(), break_even=make_break_even())

    sentence = bottom_line_r2(run, brief_context, plan)

    assert sentence.endswith(
        "One plan would meet R2 with 0.3% more pipeline capacity or 0.2% less demand; the capacities are assumptions "
        "of the twin, not data, so the verdict turns on how accurate they are."
    )
    assert "peaking" not in sentence


@pytest.mark.parametrize(
    ("input_name", "move", "ending"),
    [
        ("Pipeline capacity", 0.02, "the capacities are assumptions of the twin, not data, so the verdict turns on "
         "how accurate they are."),
        ("Pipeline capacity", 0.021, "the capacities are assumptions of the twin, not data."),
        ("Storage withdrawal limit", 0.3, "the capacities and limits are assumptions of the twin, not data."),
    ],
)
def test_the_verdict_is_said_to_turn_on_the_assumptions_only_for_a_small_move(
    run, brief_context, input_name, move, ending,
):
    table = make_break_even().iloc[[0]].assign(input=input_name, plan_move=move)
    plan = dataclasses.replace(plan_missing_r2_below_the_ceiling(), break_even=table)

    assert bottom_line_r2(run, brief_context, plan).endswith(ending)


@pytest.mark.parametrize("moves", [[], ["Storage capacity"]])
def test_the_bottom_line_names_no_move_when_none_was_found(run, brief_context, moves):
    table = make_break_even()
    plan = dataclasses.replace(
        plan_missing_r2_below_the_ceiling(), break_even=table[table["input"].isin(moves)]
    )

    assert "One plan would meet R2" not in bottom_line_r2(run, brief_context, plan)


def test_the_bottom_line_names_no_move_when_a_plan_meets_r2_on_todays_inputs(run, brief_context):
    plan = dataclasses.replace(plan_missing_r2_below_the_ceiling(), break_even=make_break_even().assign(plan_move=0.0))

    assert "One plan would meet R2" not in bottom_line_r2(run, brief_context, plan)


def plan_missing_r2_at_the_ceiling(*, protected_lowest: dict[str, float] | None = None):
    plan = make_plan()
    stormy_coldest_case(plan, 0.95, bound=0.95)
    for asset_id, lowest in (protected_lowest or {}).items():
        plan.site_protection.loc[plan.site_protection["asset_id"] == asset_id, "lowest_served_fraction"] = lowest
    return plan


def test_the_bottom_line_says_r2_is_met_with_the_worst_case(run, brief_context):
    plan = make_plan()
    plan.surge_outcomes["served_fraction"] = 0.99
    plan.surge_outcomes["capacity_bound_served_fraction"] = 0.995

    sentence = bottom_line_r2(run, brief_context, plan)

    assert sentence.startswith("The plan meets R2")
    assert "the worst case serves 99.0%" in sentence


def test_the_bottom_line_names_the_protection_that_would_meet_r2(run, brief_context):
    plan = plan_missing_r2_at_the_ceiling(protected_lowest={"LNG-A": 0.9882})

    sentence = bottom_line_r2(run, brief_context, plan)

    assert "misses R2" in sentence and "serves 95.0%" in sentence
    assert "no commitment could serve more than 95.0% there" in sentence
    assert "Protecting LNG-A from flood would meet it, with a worst case of 98.8%" in sentence
    assert (
        "save $0.30M of expected cost a year (under assumed surge probabilities; it leaves out repair costs and "
        "safety)"
    ) in sentence


def test_the_bottom_line_speaks_of_no_probabilities_when_the_storm_is_certain(run, brief_context):
    plan = plan_missing_r2_at_the_ceiling(protected_lowest={"LNG-A": 0.9882})
    # A run that sets a storm as certain weighs that one surge alone.
    plan.surge_outcomes["surge_m"] = 2.0

    sentence = bottom_line_r2(run, brief_context, plan)

    assert "(with the storm certain in this run; it leaves out repair costs and safety)" in sentence
    assert "probabilities" not in sentence


def test_the_bottom_line_names_a_less_valuable_site_when_only_it_meets_r2(run, brief_context):
    plan = plan_missing_r2_at_the_ceiling(protected_lowest={"CS-A-1": 0.985})

    sentence = bottom_line_r2(run, brief_context, plan)

    assert "Protecting CS-A-1 from flood would meet it, with a worst case of 98.5%" in sentence
    assert "$0.05M" in sentence


@pytest.mark.parametrize("sites", ["none meets the target", "no table", "no flooded site"])
def test_the_bottom_line_states_the_gas_needed_when_no_protection_meets_r2(run, brief_context, sites):
    plan = plan_missing_r2_at_the_ceiling()
    # The two tables list the same protections, so a run without them has no target study of a site either.
    plan = dataclasses.replace(plan, service_target=plan.service_target.head(0))
    if sites == "no table":
        plan = dataclasses.replace(plan, site_protection=plan.site_protection.head(0))
    if sites == "no flooded site":
        every_site = plan.site_protection[plan.site_protection["asset_id"] == "every site"]
        plan = dataclasses.replace(plan, site_protection=every_site)

    sentence = bottom_line_r2(run, brief_context, plan)

    assert "This is a capacity limit" in sentence
    assert "needs 600 MMcf more gas" in sentence
    assert "Protecting" not in sentence


def test_the_bottom_line_treats_a_ceiling_short_of_the_target_as_an_upper_bound(run, brief_context):
    plan = make_plan()
    stormy_coldest_case(plan, 0.95, bound=0.96)

    sentence = bottom_line_r2(run, brief_context, plan)

    assert "No commitment could serve more than 96.0% in the worst case" in sentence
    assert "capacity rules out the target there, and the plan falls short even of that ceiling" in sentence
    # The ceiling is chosen for each case alone: no one set of commitments is shown to reach it everywhere.
    assert "could serve at least" not in sentence and "in every case" not in sentence


def test_the_bottom_line_does_not_blame_capacity_when_the_ceiling_clears_the_target(run, brief_context):
    plan = make_plan()
    plan.surge_outcomes["capacity_bound_served_fraction"] = 0.995
    stormy_coldest_case(plan, 0.95, bound=0.99)

    sentence = bottom_line_r2(run, brief_context, plan)

    assert "could serve up to 99.0% in the worst case, so capacity alone does not explain the miss" in sentence
    assert "capacity limit" not in sentence


def test_the_bottom_line_does_not_print_a_narrow_miss_as_the_target(run, brief_context):
    plan = make_plan()
    plan.surge_outcomes["served_fraction"] = 1.0
    stormy_coldest_case(plan, 0.97963, bound=0.97963)

    sentence = bottom_line_r2(run, brief_context, plan)

    assert "97.96%" in sentence and "98.0%" not in sentence


@pytest.mark.parametrize(
    ("protected_lowest", "ending"),
    [
        (None, "the worst case serves 95.0%."),
        ({"LNG-A": 0.9882}, "(under assumed surge probabilities; it leaves out repair costs and safety)."),
    ],
)
def test_the_bottom_line_omits_the_ceiling_a_run_did_not_store(run, brief_context, protected_lowest, ending):
    plan = plan_missing_r2_at_the_ceiling(protected_lowest=protected_lowest)
    plan = dataclasses.replace(plan, surge_outcomes=plan.surge_outcomes.drop(columns=[
        "capacity_bound_served_fraction", "capacity_bound_unserved_mmcf", "capacity_bound_limits",
    ]))

    sentence = bottom_line_r2(run, brief_context, plan)

    assert sentence.endswith(ending)
    assert "commitment could" not in sentence and "capacity limit" not in sentence


def test_the_bottom_line_judges_a_run_with_no_surge_states_on_its_weather_years(run, brief_context):
    plan = make_plan()
    plan = dataclasses.replace(
        plan, surge_outcomes=plan.surge_outcomes.head(0), site_protection=plan.site_protection.head(0),
    )

    sentence = bottom_line_r2(run, brief_context, plan)

    assert "in every weather year it was fitted to" in sentence
    assert "storm" not in sentence
    assert "serves 97.3%" in sentence


def champion_from_the_brief_query(run, brief_context, forecast) -> str:
    """What the champion claim's own SQL answers against the backtest rows of ``forecast``."""
    run.save(forecast, node_id=0, node_type="test", consumed=[])
    soup = parse(render_brief(make_artifacts(forecast=forecast), brief_context)[0])
    entry = next(e for e in evidence_entries(soup) if e.p.get_text().startswith("Champion forecast model"))
    return run.warehouse.query(entry.select_one("pre.sql code").get_text())["value"].iloc[0]


@pytest.mark.parametrize(
    ("mase", "coverage", "expected"),
    [
        # each step: seasonal_naive, hdd_regression, gbm
        ((1.0, 0.60, 0.50), (0.80, 0.80, 0.80), "gbm"),
        ((1.0, 0.60, 0.59), (0.80, 0.80, 0.80), "hdd_regression"),  # under 5 percent better is not enough
        ((1.0, 0.60, 0.30), (0.80, 0.80, 0.60), "hdd_regression"),  # dishonest intervals are not promoted
        ((1.0, 1.20, 0.97), (0.80, 0.80, 0.80), "seasonal_naive"),
    ],
)
def test_the_champion_query_applies_the_promotion_rule_to_the_backtest(
    run, brief_context, mase, coverage, expected,
):
    models = ("seasonal_naive", "hdd_regression", "gbm")
    backtest = pd.DataFrame([
        {"model": m, "horizon_days": h, "mase": e, "coverage_80": c, "folds": 5}
        for m, e, c in zip(models, mase, coverage, strict=True) for h in (1, 7)
    ])
    # The artifact names a champion the rows may not support: the query must not just echo it.
    forecast = dataclasses.replace(make_forecast(), champion="gbm", backtest=backtest)
    assert champion_from_the_brief_query(run, brief_context, forecast) == expected


def test_changing_the_plan_cost_changes_the_bottom_line(artifacts, brief_context):
    base = section_text(parse(render_brief(artifacts, brief_context)[0]), "bottom-line")
    cheaper = make_artifacts(plan=make_plan(optimised_cost=100.0))
    changed = section_text(parse(render_brief(cheaper, brief_context)[0]), "bottom-line")
    assert "$120.50M" in base and "$102.00M" in changed and "$120.50M" not in changed
    assert "$23.50M" in changed and "$26.00M" in changed


def test_a_crack_derate_shows_its_asset_reason_and_evidence(brief_context):
    cracked = make_artifacts(capacity=make_capacity(crack_on="CS-B-2"))
    soup = parse(render_brief(cracked, brief_context)[0])
    section = soup.find(id="changes").find_next("div", class_="table-wrap")
    row = next(tr for tr in section.select("tbody tr") if "CS-B-2" in tr.get_text())
    text = reading_text(row)
    assert "crack repair" in text and "20.0%" in text
    assert "Health alert" in text and "2 photos classed as crack" in text
    clean = parse(render_brief(make_artifacts(), brief_context)[0])
    assert "crack repair" not in section_text(clean, "changes")


def test_each_overhaul_is_listed_with_its_window_usual_date_and_chosen_month(rendered):
    _, _, soup = rendered
    rows = soup.find(id="maintenance").find_next("table").select("tbody tr")
    assert [[reading_text(td) for td in row.find_all(["th", "td"])] for row in rows] == [
        ["CS-A-2", "Nov 2026", "Mar 2027", "6 Mar 2027", "Nov 2026", "no"],
        ["CS-C-1", "Nov 2026", "Jun 2027", "4 Jun 2027", "Jun 2027", "yes"],
    ]
    assert "1 of 2 overhauls" in section_text(soup, "maintenance")


def test_the_value_of_choosing_the_months_is_headlined_out_of_sample_with_in_sample_labelled(rendered):
    _, _, soup = rendered
    section = soup.find(id="maintenance")
    head = reading_text(section.find_next("strong"))
    assert head.startswith("On weather years held out from the fit,")
    assert "$1.25M less" in head and "$3.00M" not in head
    text = section_text(soup, "maintenance")
    assert "In sample" in text and "$3.00M less" in text


def test_a_move_inside_the_usual_month_is_counted_as_a_move(run, brief_context):
    """December-only window, usual start 26 December: the chosen month is the usual one, the date is not."""
    december = MONTHS[1]
    plan = make_plan()
    plan.maintenance.loc[1, ["earliest_month", "latest_month", "rule_month", "chosen_month"]] = [december] * 4
    plan.maintenance.loc[1, ["rule_start_date", "kept_usual_date"]] = [date(2026, 12, 26), False]
    built = make_artifacts(plan=plan)
    save_all(run, built)

    html, claims = render_brief(built, brief_context)

    assert "2 of 2 overhauls" in section_text(parse(html), "maintenance")
    moved = claims[claims["text"].str.startswith("Overhauls moved off their usual dates")]
    assert run.warehouse.query(moved["sql"].iloc[0])["value"].iloc[0] == 2


def test_the_flood_section_reports_the_premium_the_surge_states_and_the_worst_case(rendered):
    _, claims, soup = rendered
    text = section_text(soup, "flood")
    assert "$0.40M" in text
    rows = soup.find(id="flood").find_next("table").select("tbody tr")
    assert [[reading_text(td) for td in row.find_all(["th", "td"])] for row in rows] == [
        ["No surge", "90.0%", "97.3%"],
        ["3 m surge", "10.0%", "96.3%"],
    ]
    assert "assumptions of the twin, not measured" in text
    assert "averages over these surge states" in text
    assert "96.3% of demand, in weather year 2021 with a 3 m surge" in text
    worst = claims[claims["text"].str.startswith("Lowest served fraction in any weather year and surge state")]
    assert set(worst["method"]) == {"recomputes"}


def test_the_flood_section_names_the_site_most_worth_protecting(rendered):
    _, claims, soup = rendered
    text = section_text(soup, "flood")

    assert "most worth protecting is LNG-A: it saves $0.30M" in text
    assert "worst case of 97.5%, which misses the 98% target of R2" in text
    assert "the limits of the premium above apply to it too" in text
    assert "repair costs and safety are left out" in text
    assert "could bias the premium either way" in text
    assert "lower bound" not in text
    site = claims[claims["text"].str.startswith("Flooded site whose protection")]
    assert list(site["method"]) == ["recomputes"]


def test_the_protection_of_a_site_under_a_certain_storm_rests_on_no_probabilities(run, brief_context):
    plan = make_plan()
    certain = plan.surge_outcomes.query("surge_m > 0").assign(probability=1.0)
    built = make_artifacts(plan=dataclasses.replace(plan, surge_outcomes=certain))

    text = section_text(parse(render_brief(built, brief_context)[0]), "flood")

    assert "The storm is certain in this run." in text
    assert "leaves out repair costs and safety, so on those counts it understates what protection is worth" in text
    assert "assumed surge probabilities" not in text
    assert "lower bound" not in text


def test_flood_risk_that_moves_no_commitment_is_reported_from_the_stored_commitments(rendered):
    _, claims, soup = rendered
    text = section_text(soup, "flood")
    assert "0 commitments" in text and "no storm" in text
    count = claims[claims["text"].str.startswith("Commitments of the optimised plan that flood risk changed")]
    assert set(count["method"]) == {"recomputes"}


def test_the_commitments_flood_risk_moved_are_named(run, brief_context):
    plan = make_plan()
    plan.by_month.loc[2, "peaking_active_without_flood"] = False
    plan.by_month.loc[3, "nomination_without_flood_mmcf"] += 50.0
    plan.maintenance.loc[0, "chosen_month_without_flood"] = MONTHS[1]
    built = make_artifacts(plan=plan)
    save_all(run, built)

    html, claims = render_brief(built, brief_context)

    text = section_text(parse(html), "flood")
    assert "3 commitments" in text
    assert "pipeline nominations in Feb 2027" in text
    assert "peaking contracts in Jan 2027" in text
    assert "timing of the CS-A-2 overhaul" in text
    assert_claims_hold(run.warehouse, claims[claims["text"].str.contains("flood risk changed")])


def test_the_flood_claims_hold_in_a_run_with_no_movable_overhaul(run, brief_context):
    built = make_artifacts(plan=make_plan(movable=False))
    save_all(run, built)

    _, claims = render_brief(built, brief_context)

    assert_claims_hold(run.warehouse, claims[claims["text"].str.contains("flood risk changed")])


def test_choosing_the_months_that_costs_more_out_of_sample_is_reported_as_more(brief_context):
    plan = make_plan(held_out_maintenance_extra=-0.75)
    soup = parse(render_brief(make_artifacts(plan=plan), brief_context)[0])
    assert "$0.75M more" in reading_text(soup.find(id="maintenance").find_next("strong"))


def test_a_run_with_no_movable_overhaul_says_so_and_states_no_saving(brief_context):
    soup = parse(render_brief(make_artifacts(plan=make_plan(movable=False)), brief_context)[0])
    text = section_text(soup, "maintenance")
    assert "No overhaul could be moved" in text
    assert "$" not in text


def test_the_derate_section_says_movable_overhauls_are_counted_elsewhere(rendered):
    _, _, soup = rendered
    text = section_text(soup, "changes")
    assert "not counted here" in text
    assert soup.find("a", href="#maintenance")


def test_demand_reduction_is_listed_by_month(rendered):
    _, _, soup = rendered
    text = section_text(soup, "changes")
    assert "Nov 2026" in text and "Oct 2027" in text and "5" in text


def test_forecast_section_reports_champion_mase_coverage_drift_and_spread(rendered):
    _, _, soup = rendered
    text = section_text(soup, "forecast")
    assert "gbm" in text and "0.620" in text and "1.000" in text and "79.0%" in text and "0.070" in text
    assert "3 weather-year scenarios" in text and "weather year 2021" in text


def test_forecast_section_shows_the_honest_error_and_labels_the_known_weather_one_a_diagnostic(rendered):
    _, _, soup = rendered
    table = soup.find(id="forecast").find_next("table")
    headers = [th.get_text() for th in table.select("thead th")]
    first_row = [reading_text(td) for td in table.select_one("tbody tr").find_all(["th", "td"])]
    assert first_row[headers.index("Champion MASE")] == "0.620"
    assert first_row[headers.index("Champion MASE given actual weather (diagnostic)")] == "0.440"
    text = section_text(soup, "forecast")
    assert "send-out only through the last month end" in " ".join(text.split())
    assert "weather known up to that day" in " ".join(text.split())
    assert "month ahead" in text and "6.3%" in text and "11.8%" in text


def test_model_quality_is_labelled_synthetic(rendered):
    _, _, soup = rendered
    text = section_text(soup, "quality")
    assert "synthetic data" in text and "popularity" in text and "raw_pixels" in text
    assert "above the popular baseline" in text
    assert "handcrafted) is above the best simpler baseline (colour_histogram)" in text


def test_a_simpler_embedder_that_wins_is_reported_as_beating_the_default(brief_context):
    findings = make_findings()
    findings.metrics.loc[findings.metrics["embedder"] == "colour_histogram", "recall_at_1"] = 0.9
    soup = parse(render_brief(make_artifacts(findings=findings), brief_context)[0])
    text = section_text(soup, "quality")
    assert "handcrafted) is not above the best simpler baseline (colour_histogram)" in text


def test_method_footer_names_real_derived_and_synthetic_sources(rendered):
    _, _, soup = rendered
    footer = soup.find("footer").get_text(" ")
    for name in ("weather_daily", "gas_monthly", "NOAA", "EIA", "sendout_daily", "assets", "customers", "inspections"):
        assert name in footer
    assert "run-1" in footer and "2026-10-31" in footer
    assert "not a language model" in footer


def test_provenance_comes_from_the_catalog():
    provenance = default_source_provenance()
    assert provenance["weather_daily"] == "real" and provenance["assets"] == "synthetic"
    assert provenance["sendout_daily"] == "derived"


def test_data_strings_are_escaped(brief_context):
    nasty = '<script>alert("x")</script> & co'
    artifacts = make_artifacts(
        capacity=make_capacity(crack_on=nasty), findings=make_findings(crack_on=nasty),
    )
    context = BriefContext(
        run_id="r<1>&", graph_name="g<b>", as_of=date(2026, 10, 31), variables={"knob<x>": "a&b<c>"},
    )
    html, claims = render_brief(artifacts, context)
    soup = parse(html)
    assert soup.find("script") is None
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "g<b>" not in html and "r<1>" not in html and "a&b<c>" not in html
    assert nasty in soup.get_text()
    assert claims["text"].str.contains(nasty, regex=False).any()


def test_runs_inside_the_time_budget(artifacts, brief_context):
    with stopwatch() as timing:
        render_brief(artifacts, brief_context)
    # Rendering took 0.05 s of CPU. 3 times that is small enough for one garbage collection to fail it,
    # so the budget is 1 s.
    assert timing.cpu_seconds < 1.0


def test_node_writes_the_brief_file_and_sets_claims(run):
    built = make_artifacts()
    save_all(run, built)
    registry = NodeRegistry()
    register(registry)
    description = registry.find("report.brief")
    assert [p.name for p in description.inputs][:2] == ["exec", "plan"]
    inputs = {name: getattr(built, name) for name, _ in ARTIFACT_PINS}
    outputs = run_node(description, run, inputs=inputs)
    brief = outputs["brief"]
    assert isinstance(brief, Brief)
    path = run.settings.out_dir / "brief-run-1.html"
    assert brief.path == str(path) and path.exists()
    soup = parse(path.read_text(encoding="utf-8"))
    assert len(soup.select("ol.evidence > li")) == len(brief.claims)
    assert run.warehouse.query("SELECT count(*) AS n FROM art_brief_claims")["n"].iloc[0] == len(brief.claims)
