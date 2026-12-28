"""The month by month table a supply planner acts on."""

from __future__ import annotations

import pytest

from citygate.report import render_brief
from tests.report.builders import MONTHS
from tests.report.test_brief import parse, reading_text


@pytest.fixture
def brief(artifacts, brief_context):
    html, claims = render_brief(artifacts, brief_context)
    return parse(html), claims


def table_rows(soup) -> list[list[str]]:
    table = soup.find(id="monthly-plan").find_next("table")
    return [[reading_text(cell) for cell in row.find_all(["th", "td"])] for row in table.select("tbody tr")]


def test_each_plan_month_shows_its_commitments_and_the_year_is_totalled(brief):
    soup, _ = brief
    rows = table_rows(soup)
    assert len(rows) == len(MONTHS) + 1
    assert rows[0] == ["Nov 2026", "2,000", "No", "CS-A-2", "2,100"]
    assert rows[2] == ["Jan 2027", "2,182", "Yes", "None", "2,282"]
    assert rows[-1] == ["Total for the year", "30,000", "3 months", "2", "31,200"]


def test_nominations_and_yearly_expectations_are_cited(brief):
    soup, claims = brief
    nominations = claims[claims["text"].str.startswith("Pipeline nomination of the optimised plan in ")]
    assert len(nominations) == len(MONTHS)
    expected = claims[claims["text"].str.contains("over the plan year, the mean over the fitted weather years")]
    assert [float(v) for v in expected["expected_value"]] == pytest.approx([1000.0, 170.0, 4.0])
    note = reading_text(soup.find(id="monthly-plan").find_next("table").find_next("p"))
    assert "before the weather is known" in note
