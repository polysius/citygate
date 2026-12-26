"""What is specific to the citygate warehouse: prompt text, few-shot examples and table notes.

The state machine, the guard and retrieval are subject-neutral. The source project kept one Domain per
database (Formula 1, taxi); citygate has one.
"""

from __future__ import annotations

from dataclasses import dataclass

LATEST_RUN = "(SELECT run_id FROM runs WHERE status = 'ok' ORDER BY started_at DESC LIMIT 1)"


@dataclass(frozen=True)
class Domain:
    name: str
    subject: str
    sql_system: str
    few_shot: str
    refuse_message: str
    no_documents_message: str
    terms: frozenset[str]  # words that mark a question as being about this subject
    document_terms: tuple[str, ...]  # words that send a question to the filings search
    table_notes: dict[str, str]  # hand-written, one per table (gold, artifact and run-store tables)


CITYGATE = Domain(
    name="citygate",
    subject="a Massachusetts gas utility: send-out, weather, customers, assets and the winter supply plan",
    sql_system=f"""You write DuckDB queries over the warehouse of a Massachusetts gas utility.
Rules:
- Reply with JSON {{"sql": ..., "rationale": ...}}. The sql is exactly one SELECT query.
- Use only the tables and columns in the schema you are given.
- Gold tables (fct_*, dim_*) hold history. Gas volumes are in MMcf, prices in $/Mcf, temperatures in F.
- Artifact tables (art_*) keep the rows of every run. Unless the question names a run, read only the
  latest run: WHERE run_id = {LATEST_RUN}.
- fct_sendout_daily has one row per date and sector (residential, commercial).
- Return only the columns the question asks for.""",
    # Deliberately unrelated to the benchmark questions, so the examples do not leak answers.
    few_shot="""Examples:

Question: What was the average commercial citygate price in 2019?
SQL: SELECT round(avg(citygate_price), 2) FROM fct_gas_monthly WHERE year(month) = 2019

Question: How many days in 2022 had a high above 90 F?
SQL: SELECT count(*) FROM fct_weather_daily WHERE year(date) = 2022 AND tmax_f > 90

Question: How many assets does each resource have?
SQL: SELECT resource, count(*) FROM dim_asset GROUP BY resource
""",
    refuse_message=(
        "I can only answer questions about this gas utility: send-out, weather, customers, assets, "
        "recommendations and the supply plan. I cannot change data."
    ),
    no_documents_message="That question is about the filed documents, and no document search is connected.",
    terms=frozenset([
        "gas", "utility", "send", "sendout", "out", "weather", "temperature", "cold", "coldest",
        "warmest", "hottest", "hot", "warm", "winter", "summer", "day", "days", "month", "months",
        "year", "years", "season", "plan", "supply", "nomination", "nominations", "peaking", "pipeline",
        "storage", "lng", "asset", "assets", "capacity", "derate", "derates", "customer", "customers",
        "offer", "offers", "recommendation", "recommendations", "recommended", "price", "prices",
        "demand", "forecast", "scenario", "scenarios", "residential", "commercial", "degree", "heating",
        "hdd", "mmcf", "cost", "served", "unserved", "run", "runs", "inspection", "inspections",
        "defect", "flood", "variance", "revenue", "health", "alert", "alerts", "compressor",
        "interaction", "interactions", "enroll", "enrollment", "station", "stations", "town", "towns",
        "segment", "segments",
    ]),
    document_terms=(
        "filing", "filings", "filed", "rate case", "tariff", "docket", "regulator", "regulatory",
        "inspection standard", "document", "documents",
        # "supply plan" names both the filing and the optimiser's plan; asking what it says means the filing.
        "say about", "says about", "said about",
    ),
    table_notes={
        "runs": (
            "One row per graph run: run_id, graph, started_at, finished_at, status. The latest "
            "run is the newest started_at."
        ),
        "artifacts": "Lineage: one row per artifact a run produced (run_id, artifact_id, kind, node_id, node_type).",
        "art_quality_checks": "Data quality checks of a lakehouse build: source, check, passed (bool), detail.",
        "art_forecast_points": (
            "Daily send-out forecast per target_date with 80 and 95 percent "
            "intervals (point, lower_80, upper_80, lower_95, upper_95)."
        ),
        "art_forecast_backtest": (
            "Backtest of each forecast model: mase, 80 percent interval "
            "coverage and folds per horizon."
        ),
        "art_demand_scenarios": (
            "Monthly residential and commercial demand in MMcf for the plan year "
            "under each historical weather year (scenario)."
        ),
        "art_demand_adjustment": (
            "Residential demand removed by recommended efficiency programs, per "
            "month and offer category."
        ),
        "art_supply_terms": (
            "Supply contract terms read from the filings: pipeline, storage and "
            "peaking capacity, fees and penalties."
        ),
        "art_asset_health": (
            "Predicted remaining useful life (cycles), anomaly score and alert flag "
            "for each compressor unit."
        ),
        "art_asset_health_metrics": "Accuracy of the remaining-life models (rmse, nasa_score).",
        "art_inspection_findings": "Defect class predicted for each inspection photo of an asset, with confidence.",
        "art_inspection_metrics": "Accuracy of the visual-search embedders (recall_at_1, mean_ap).",
        "art_flood_impact": "Flood depth at each asset for a storm surge (surge_m) in a storm month.",
        "art_capacity": (
            "Share of pipeline, peaking and storage capacity still available in each "
            "plan month, after derates."
        ),
        "art_capacity_derates": (
            "Why each asset lost capacity: asset_id, resource, month, "
            "lost_fraction and the reason (health, flood, defect)."
        ),
        "art_recommendations": "Ranked offers per customer: rank 1 is the best, with score and enroll_probability.",
        "art_recsys_metrics": "Accuracy of the recommender models (recall_at_10, ndcg_at_10, mrr, coverage).",
        "art_supply_plan": (
            "The optimised plan, one row per plan month: pipeline nomination_mmcf, "
            "peaking_active, mean demand, capacities and citygate price."
        ),
        "art_plan_outcomes": (
            "Cost and service of the plan under each weather scenario: "
            "total_cost_musd, unserved_mmcf, served_fraction."
        ),
        "art_plan_strategies": "Expected cost and served fraction of each supply strategy the optimiser compared.",
        "art_revenue_variance": (
            "Why last gas year's revenue missed its forecast, per month: "
            "weather, volume, mix and price effects in $M."
        ),
        "art_doc_chunks": "Text chunks of the filed documents with the pages they span.",
        "art_brief_claims": "Claims in the decision brief with their verdict and the source each links to.",
    },
)
