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
        "defect", "flood", "surge", "storm", "premium", "variance", "revenue", "health", "alert", "alerts",
        "compressor",
        "interaction", "interactions", "enroll", "enrollment", "station", "stations", "town", "towns",
        "segment", "segments", "maintenance", "overhaul", "overhauls", "turbine", "turbines",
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
            "coverage and folds per horizon. month_ahead_mape and month_ahead_bias score whole months "
            "forecast ahead, one value per model repeated on each horizon; bias is the mean signed error "
            "as a fraction, positive when the model over-forecasts."
        ),
        "art_demand_scenarios": (
            "Monthly residential and commercial demand in MMcf for the plan year "
            "under each historical weather year (scenario). trend_f_per_year is the warming trend in degrees F a "
            "year that the weather years were moved along, NULL when they were replayed as recorded."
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
        "art_flood_impact": (
            "Flood depth at each asset for a storm made certain with storm_surge_m; surge_m and the depths "
            "are 0 without one. The surges the plan weighs are in art_capacity_surge_states."
        ),
        "art_capacity": (
            "Share of pipeline, peaking and storage capacity still available in each "
            "plan month, after fixed derates and before the movable overhauls the plan schedules. The storm surges "
            "the plan only weighs are not taken off; they are in art_capacity_surge_states."
        ),
        "art_capacity_surge_states": (
            "The storm-surge states the plan weighs, one row per surge_m and plan month: probability of that "
            "surge (the same on every month's row, and 1 summed over the surges; surge_m 0 is no damaging "
            "surge) and pipeline_lost, peaking_lost and storage_lost, the share of each resource it takes away."
        ),
        "art_site_protection": (
            "Which sites are worth protecting from flood: the optimised plan re-solved with one flooded site "
            "protected, one row per asset_id, and one row with asset_id 'every site'. resource is what the site "
            "feeds (NULL for 'every site'), protected_cost_musd the expected cost with it protected, value_musd "
            "the expected cost saved in the plan year (the most a year of protection is worth to the plan, under "
            "assumed surge probabilities or a storm set as certain; it leaves out repair costs and safety, so on "
            "those counts it understates what protection is worth) and lowest_served_fraction the single worst "
            "case with it protected; the service target is met at 0.98 or more."
        ),
        "art_service_target": (
            "What meeting the service target (at least 0.98 of demand in every weather year under every surge) "
            "costs: the cheapest plan that does, with nothing protected (asset_id 'no site') and with each flooded "
            "site or 'every site' protected. status is 'met', 'ceiling_short' (today's contracted capacity rules "
            "the target out), 'infeasible' (no one plan serves every case) or 'solver could not tell' (the time "
            "limit ran out first); costs are NULL unless met. added_cost_musd is the cost above the optimised plan, "
            "which has no target; protection_value_musd is the 'no site' cost less this row's. Both rest on the "
            "surge probabilities and leave out repair costs and safety. relative_gap is how far the row's cost may "
            "sit above the optimum, as a share, and is NULL unless met."
        ),
        "art_break_even": (
            "How close the service target (at least 0.98 of demand in every weather year under every surge) is, "
            "written only when the optimised plan misses it: one row per input moved alone. input is 'Pipeline "
            "capacity', 'Storage capacity', 'Peaking capacity', 'Storage withdrawal limit' or 'Demand level'. "
            "direction is 'up' for more of that input or 'down' for less; plan_move is the smallest move found, as "
            "a share of today's value (0.01 is 1 percent), at which one plan meets the target, NULL when none was "
            "found; ceiling_move is the move at which each case could be served on its own. source is 'real' or "
            "'synthetic' data. cost_musd is the expected cost of that plan, added_cost_musd that less the optimised "
            "plan's, relative_gap how far that cost may sit above its optimum, as a share, and status says how the "
            "search ended."
        ),
        "art_weather_information": (
            "What planning against every weather year is worth, on the years the plan was fitted to: plan is "
            "'optimised', 'mean_weather' (planned for the years' mean demand in each month, then costed on every "
            "year) or 'perfect_weather_foresight' (each year planned knowing it). expected_cost_musd of "
            "mean_weather less optimised is the value of the stochastic solution; optimised less "
            "perfect_weather_foresight is the expected value of perfect information. lowest_served_fraction is "
            "the single worst case, nominated_mmcf the year's pipeline nominations, peaking_months and "
            "overhaul_months what is committed; all four are NULL for perfect_weather_foresight. relative_gap is "
            "how far that plan's fit may sit above its optimum, as a share; NULL for perfect_weather_foresight."
        ),
        "art_capacity_derates": (
            "Why each asset lost capacity: asset_id, resource, month, "
            "lost_fraction and the reason (health, flood, defect). Overhauls that can "
            "be moved are not here; they are in art_maintenance_schedule."
        ),
        "art_maintenance_jobs": (
            "Turbine overhauls whose month is still open, one row per asset_id: share of the resource, "
            "duration_days, earliest_month and latest_month (plan month indexes 0 to 11) and rule_start_day, "
            "the day of the plan year the usual rule would start."
        ),
        "art_maintenance_schedule": (
            "The month the plan chose for each turbine overhaul: asset_id, earliest_month, latest_month, "
            "rule_month (the usual month), chosen_month and share of pipeline capacity. All months are dates. "
            "rule_start_date is the usual start day; kept_usual_date is false when the plan moved the job, "
            "even inside its usual month. chosen_month_without_flood and kept_usual_date_without_flood are "
            "the same choices planned as if no storm could happen."
        ),
        "art_recommendations": (
            "Ranked offers per customer: rank 1 is the best, with score and enroll_probability, the chance "
            "that showing the offer causes an enrolment the customer would not have made unprompted."
        ),
        "art_recsys_metrics": "Accuracy of the recommender models (recall_at_10, ndcg_at_10, mrr, coverage).",
        "art_supply_plan": (
            "The optimised plan, one row per plan month: pipeline nomination_mmcf, "
            "peaking_active, mean demand, capacities and citygate price. nomination_without_flood_mmcf and "
            "peaking_active_without_flood are the plan made as if no storm could happen. "
            "expected_storage_withdrawn_mmcf, expected_storage_injected_mmcf, expected_peaking_mmcf and "
            "expected_unserved_mmcf are the month's expected flows, averaged over the fitted weather years and "
            "storm-surge states."
        ),
        "art_plan_strategy_outcomes": (
            "Cost and service of every supply strategy in each weather year: strategy, weather_year, "
            "total_cost_musd, unserved_mmcf, served_fraction, averaged over storm-surge states. Strategies "
            "ending _out_of_sample are costed on the year held out from their fit."
        ),
        "art_plan_outcomes": (
            "Cost and service of the plan under each weather scenario: total_cost_musd, unserved_mmcf, "
            "served_fraction. Each is the probability-weighted mean over the storm-surge states."
        ),
        "art_plan_surge_outcomes": (
            "Cost and service of the optimised plan for every storm-surge state and weather scenario (before the "
            "storm month the plan adjusts alike in every surge state): surge_m, "
            "probability of the surge (not of the row), total_cost_musd, unserved_mmcf, served_fraction and "
            "peaking_mmcf. capacity_bound_served_fraction and capacity_bound_unserved_mmcf are the best any "
            "commitment could do in that case, ignoring cost: a plan at the bound is short for lack of capacity. "
            "capacity_bound_limits names the resources of which more would serve more."
        ),
        "art_plan_strategies": (
            "Expected cost and served fraction of each supply strategy the optimiser compared. "
            "optimised_fixed_maintenance keeps every overhaul on its usual date; names ending "
            "_out_of_sample are scored on weather years held out from the fit. expected_cost_musd weighs the "
            "storm-surge states. expected_cost_without_flood_risk_musd is the cost when planned as if no storm "
            "could happen, and flood_risk_premium_musd is the difference, what flood risk adds. "
            "lowest_served_fraction is the single worst case: the lowest served fraction in any weather year "
            "under any storm surge with a chance above zero. reference_expected_cost_musd and "
            "reference_lowest_served_fraction are the same two figures for the same commitments on the latest "
            "30 weather years as recorded, whatever window or trend the run was fitted to; use them to compare "
            "runs with different windows or trends. The flood and reference columns and lowest_served_fraction are "
            "NULL on the _out_of_sample rows, and the reference columns are NULL on runs made before they existed."
        ),
        "art_revenue_variance": (
            "Why last gas year's revenue missed its forecast, per month: "
            "weather, volume, mix and price effects in $M."
        ),
        "art_doc_chunks": "Text chunks of the filed documents with the pages they span.",
        "art_brief_claims": "Claims in the decision brief with their verdict and the source each links to.",
    },
)
