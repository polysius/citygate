import re

import pytest

from citygate.core.contracts import Citation, SupplyTerms
from citygate.docs.index import FiledDocument, build_doc_index
from citygate.docs.parser import parse_filing
from citygate.docs.supply_terms import SupplyTermsError, read_supply_terms
from citygate.docs.synth import generate
from citygate.world.fleet import FILED_SUPPLY_TERMS
from tests.docs.conftest import index_filings

PLAN_PATH = "synthetic/docs/files/gas-supply-plan.html"


def edit_plan(settings, edit) -> None:
    path = settings.resolve(PLAN_PATH)
    path.write_text(edit(path.read_text(encoding="utf-8")), encoding="utf-8")


def drop_row(label: str):
    return lambda html: re.sub(rf"<tr><td>{label}</td>.*?</tr>\n", "", html)


def test_the_terms_read_back_equal_the_filed_terms(filed_index):
    terms = read_supply_terms(filed_index.chunks)

    assert dict(terms.values) == pytest.approx(FILED_SUPPLY_TERMS)
    assert set(terms.values) == set(SupplyTerms.TERM_NAMES)


def test_every_citation_points_at_the_page_that_holds_the_table(settings, filed_index):
    terms = read_supply_terms(filed_index.chunks)

    plan = parse_filing((settings.resolve(PLAN_PATH)).read_bytes())
    table_page = plan.of_kind("table")[0].page
    assert table_page >= 3
    assert {c.page for c in terms.citations.values()} == {table_page}
    assert all(c.doc_id == "gas-supply-plan" for c in terms.citations.values())
    assert terms.citations["pipeline_capacity_mmcf"] == Citation(
        "gas-supply-plan", table_page, "Item 3. Contracted resources"
    )


def test_filing_a_different_pipeline_capacity_changes_the_terms(settings):
    generate(settings, supply_terms={"pipeline_capacity_mmcf": 41_250.0})

    terms = read_supply_terms(index_filings(settings).chunks)

    assert terms["pipeline_capacity_mmcf"] == 41_250.0
    assert terms["storage_capacity_mmcf"] == FILED_SUPPLY_TERMS["storage_capacity_mmcf"]


def test_a_deleted_row_raises_an_error_naming_the_term(settings):
    generate(settings)
    edit_plan(settings, drop_row("Storage injection fee"))

    with pytest.raises(SupplyTermsError, match="storage_injection_fee_per_mcf"):
        read_supply_terms(index_filings(settings).chunks)


def test_an_unparseable_value_raises_an_error_naming_the_term(settings):
    generate(settings)
    edit_plan(settings, lambda html: html.replace("<td>32,500</td>", "<td>to be agreed</td>"))

    with pytest.raises(SupplyTermsError, match=r"pipeline_capacity_mmcf.*to be agreed"):
        read_supply_terms(index_filings(settings).chunks)


def test_units_that_change_the_number_are_applied(settings):
    generate(settings)

    def restate(html: str) -> str:
        html = html.replace("<td>28,300</td><td>MMcf</td>", "<td>28.3</td><td>Bcf</td>")
        return html.replace("<td>0.3</td>", "<td>30%</td>")

    edit_plan(settings, restate)

    terms = read_supply_terms(index_filings(settings).chunks)

    assert terms["storage_capacity_mmcf"] == pytest.approx(28_300.0)
    assert terms["pipeline_min_take_fraction"] == pytest.approx(0.3)


def test_a_table_outside_the_contracted_resources_section_is_ignored(settings):
    generate(settings)
    decoy = (
        "<p>Superseded draft</p><table><tr><th>Term</th><th>Value</th></tr>"
        "<tr><td>Firm pipeline transportation capacity</td><td>1</td></tr></table>"
    )
    heading = "<h2>Item 4. Risk factors</h2>"
    edit_plan(settings, lambda html: html.replace(heading, heading + decoy))

    terms = read_supply_terms(index_filings(settings).chunks)

    assert terms["pipeline_capacity_mmcf"] == FILED_SUPPLY_TERMS["pipeline_capacity_mmcf"]


def test_a_missing_supply_plan_lists_every_term_as_missing():
    index = build_doc_index([FiledDocument("rate-case", b"<p>Nothing here.</p>")])

    with pytest.raises(SupplyTermsError, match="pipeline_capacity_mmcf"):
        read_supply_terms(index.chunks)
