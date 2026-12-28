import pandas as pd

from citygate.core.contracts import DocIndex, LakehouseBuild, SupplyTerms
from citygate.docs.nodes import register
from citygate.docs.search import cited_search
from citygate.docs.synth import generate
from citygate.graph.model import NodeRegistry
from citygate.graph.testing import run_node
from citygate.world.fleet import FILED_SUPPLY_TERMS
from tests.timing import stopwatch


def lakehouse() -> LakehouseBuild:
    checks = pd.DataFrame(columns=list(LakehouseBuild.CHECK_COLUMNS))
    return LakehouseBuild(batch_id="b", passed=True, checks=checks, gold_tables=())


def registry() -> NodeRegistry:
    nodes = NodeRegistry()
    register(nodes)
    return nodes


def load_dim_document(run) -> None:
    documents = pd.read_csv(run.settings.resolve("synthetic/docs/documents.csv"))
    run.warehouse.replace("dim_document", documents.assign(sha256="", source="synthetic"))


def test_the_two_nodes_are_registered_with_their_pins():
    nodes = registry()

    index_node, terms_node = nodes.find("docs.index"), nodes.find("docs.supply_terms")

    assert [p.name for p in index_node.inputs] == ["exec", "lakehouse"]
    assert [p.name for p in index_node.outputs] == ["then", "index"]
    assert [p.name for p in terms_node.inputs] == ["exec", "index", "lakehouse"]
    assert [p.name for p in terms_node.outputs] == ["then", "terms"]


def test_the_index_then_terms_run_fills_supply_terms_from_the_filed_plan(run_context):
    generate(run_context.settings)
    load_dim_document(run_context)
    nodes, build = registry(), lakehouse()

    with stopwatch() as timing:
        index = run_node(nodes.find("docs.index"), run_context, {"lakehouse": build})["index"]
        terms = run_node(
            nodes.find("docs.supply_terms"), run_context, {"index": index, "lakehouse": build}
        )["terms"]

    assert isinstance(index, DocIndex) and isinstance(terms, SupplyTerms)
    assert dict(terms.values) == FILED_SUPPLY_TERMS
    assert set(index.chunks["doc_id"]) == {
        "gas-supply-plan", "rate-case", "inspection-standard", "efficiency-programs"
    }
    # Both nodes took 0.06 s of CPU. 3 times that is small enough for one garbage collection to fail it,
    # so the budget is 1 s.
    assert timing.cpu_seconds < 1
    assert run_context.warehouse.query("SELECT count(*) AS n FROM art_supply_terms")["n"][0] == 10


def test_filing_a_different_capacity_changes_what_the_optimiser_will_read(run_context):
    generate(run_context.settings, supply_terms={"pipeline_capacity_mmcf": 36_000.0})
    load_dim_document(run_context)
    nodes, build = registry(), lakehouse()

    index = run_node(nodes.find("docs.index"), run_context, {"lakehouse": build})["index"]
    terms = run_node(nodes.find("docs.supply_terms"), run_context, {"index": index, "lakehouse": build})["terms"]

    assert terms["pipeline_capacity_mmcf"] == 36_000.0


def test_cited_search_returns_text_score_and_a_page_citation(filed_index):
    hits = cited_search(filed_index, "which LNG plant floods in a storm surge", k=3)

    assert hits[0].citation.doc_id == "gas-supply-plan"
    assert hits[0].citation.page == 6
    assert "LNG-A" in hits[0].text
    assert hits[0].score >= hits[-1].score > 0
    assert len(hits) <= 3


def test_cited_search_with_no_matching_words_returns_nothing(filed_index):
    assert cited_search(filed_index, "zzzz qqqq", k=5) == []
