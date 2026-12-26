"""The column catalogue built from the live warehouse, and the two-leg retrieval over it."""

from __future__ import annotations

import pandas as pd
import pytest

from citygate.agent.catalogue import Layer, build_catalogue, layer_of
from citygate.agent.domains import CITYGATE
from citygate.agent.retrieval import BM25, SchemaRetriever, infer_joins, reciprocal_rank_fusion, render_schema, tokenise
from citygate.core.contracts import Capacity, SupplyPlan


@pytest.fixture
def catalogue(agent_warehouse):
    return build_catalogue(agent_warehouse)


def tables_of(docs):
    return {doc.table for doc in docs}


def test_gold_tables_are_described_by_the_core_catalog(catalogue):
    sendout = [d for d in catalogue if d.table == "fct_sendout_daily"]
    assert {d.column for d in sendout} == {"date", "sector", "mmcf", "source"}
    assert all(d.layer is Layer.GOLD and "spreading" in d.text for d in sendout)


def test_every_artifact_table_present_is_introspected_with_a_hand_written_description(catalogue):
    derates = {d.column: d for d in catalogue if d.table == "art_capacity_derates"}
    assert {"run_id", "asset_id", "lost_fraction", "reason"} <= set(derates)
    assert all(d.layer is Layer.ARTIFACT and "Why each asset lost capacity" in d.text for d in derates.values())


@pytest.mark.parametrize(
    ("table", "columns"),
    [
        ("art_maintenance_jobs", Capacity.MAINTENANCE_COLUMNS),
        ("art_maintenance_schedule", SupplyPlan.MAINTENANCE_COLUMNS),
    ],
)
def test_the_maintenance_tables_have_hand_written_descriptions(agent_warehouse, table, columns):
    agent_warehouse.replace(table, pd.DataFrame([dict.fromkeys(("run_id", *columns), "x")]))
    docs = [d for d in build_catalogue(agent_warehouse) if d.table == table]
    assert docs and all("overhaul" in d.text for d in docs)


def test_an_artifact_table_of_an_unknown_kind_gets_a_generic_description(agent_warehouse):
    agent_warehouse.replace("art_brand_new", pd.DataFrame({"run_id": ["r"], "widget_count": [3]}))
    docs = [d for d in build_catalogue(agent_warehouse) if d.table == "art_brand_new"]
    assert {d.column for d in docs} == {"run_id", "widget_count"}
    assert all("Artifact table written by a run" in d.text for d in docs)


def test_lakehouse_marts_are_included_when_the_warehouse_has_them(agent_warehouse):
    agent_warehouse.replace("metric_customer_segments", pd.DataFrame({
        "segment": ["residential"], "heating_system": ["gas_boiler"], "customers": [10], "avg_annual_therms": [700.0],
    }))
    docs = [d for d in build_catalogue(agent_warehouse) if d.table == "metric_customer_segments"]
    assert {d.column for d in docs} == {"segment", "heating_system", "customers", "avg_annual_therms"}
    assert docs[0].layer is Layer.MART and "average annual therms" in docs[0].text


def test_the_run_store_is_included(catalogue):
    assert {"runs"} <= tables_of(catalogue)
    assert layer_of("runs") is Layer.RUN_STORE


def test_scoring_truth_and_unclassified_tables_are_never_exposed(catalogue):
    assert tables_of(catalogue).isdisjoint({"silver_secret", "eval_sensor_truth"})
    assert layer_of("eval_sensor_truth") is None and layer_of("bronze_assets") is None


def test_a_gold_table_the_warehouse_lacks_is_not_listed(catalogue):
    assert "fct_sensor_readings" not in tables_of(catalogue)


def test_bm25_ranks_the_document_with_the_rare_matching_word_first():
    bm25 = BM25([tokenise("gas storage field"), tokenise("gas pipeline station"), tokenise("gas peaking plant")])
    scores = bm25.scores(tokenise("storage"))
    assert scores.argmax() == 0 and scores[1] == scores[2] == 0


def test_bm25_weights_never_go_negative_for_a_word_in_every_document():
    bm25 = BM25([tokenise("gas storage"), tokenise("gas pipeline")])
    assert (bm25.scores(["gas"]) > 0).all()


def test_the_ngram_leg_finds_a_word_form_that_bm25_misses(catalogue):
    retriever = SchemaRetriever(catalogue)
    # "recommend" never appears as a whole word in the catalogue ("recommendations" does).
    assert retriever.bm25_search("recommend", 10) == []
    assert "art_recommendations" in tables_of(retriever.ngram_search("recommend", 20))


def test_reciprocal_rank_fusion_rewards_agreement_between_rankers(catalogue):
    a, b, c = catalogue[0], catalogue[1], catalogue[2]
    fused = reciprocal_rank_fusion([[a, b], [c, b]], k=3)
    assert fused[0] == b and set(fused) == {a, b, c}


@pytest.mark.parametrize(
    ("question", "table", "column"),
    [
        ("Which assets lost capacity and why?", "art_capacity_derates", "reason"),
        ("Which month of the plan has the highest nomination?", "art_supply_plan", "nomination_mmcf"),
        ("What was the total residential send-out in January 2025?", "fct_sendout_daily", "mmcf"),
        ("What is the top recommended offer category?", "dim_offer", "category"),
    ],
)
def test_retrieval_finds_the_columns_a_question_needs(catalogue, question, table, column):
    keys = {doc.key for doc in SchemaRetriever(catalogue).retrieve(question, k=25)}
    assert f"{table}.{column}" in keys


def test_joins_are_inferred_from_shared_keys(catalogue):
    joins = infer_joins(catalogue, {"fct_interactions", "dim_offer", "dim_customer", "art_recommendations", "runs"})
    assert ("fct_interactions", "offer_id", "dim_offer", "offer_id") in joins
    assert ("art_recommendations", "customer_id", "dim_customer", "customer_id") in joins
    assert ("art_recommendations", "run_id", "runs", "run_id") in joins
    assert all(owner != table for table, _, owner, _ in joins)


def test_the_rendered_schema_carries_join_keys_and_pulls_in_runs_for_artifact_tables(catalogue):
    retrieved = [d for d in catalogue if d.key in {"art_recommendations.rank", "dim_offer.category"}]
    text = render_schema(retrieved, catalogue, CITYGATE.table_notes)
    assert "TABLE runs" in text and "started_at" in text
    assert "art_recommendations.offer_id = dim_offer.offer_id" in text
    assert "art_recommendations.run_id = runs.run_id" in text
