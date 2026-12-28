"""Run the decision cycle and its what-ifs, read the runs back and write the page."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from citygate.agent.benchmark import load_questions
from citygate.core.settings import DEFAULT_SEED, Settings
from citygate.core.warehouse import Warehouse
from citygate.decision.break_even import COLUMNS as BREAK_EVEN_COLUMNS
from citygate.decision.nodes import PLAN_TIME_LIMIT_SECONDS
from citygate.decision.plan_backtest import CurrentSystem, plan_backtest
from citygate.decision.sensitivity import PlanInputs, sensitivity_table
from citygate.decision.weather_uncertainty import bootstrap_weather_value
from citygate.forecast.scenario_backtest import past_plan_starts, scenario_backtest
from citygate.forecast.scenarios import weather_candidates
from citygate.forecast.series import sendout_by_sector, weather_daily
from citygate.graph import GraphRunError
from citygate.model_value import decision_of, plan_inputs_of, stored_reading, value_models
from citygate.pipeline import DECISION_CYCLE, run_pipeline
from citygate.recsys.synth import true_enrolment_probability
from citygate.recsys.uptake import shown_offers
from citygate.results.page import render_results
from citygate.results.programs import PROGRAMS_OFF
from citygate.results.readings import Tables, is_trended, setting_label, weather_year_count

# The tables a run stamps with its run id, and the tables of the world, which every run shares.
RUN_TABLES = (
    "art_plan_strategies", "art_supply_plan", "art_maintenance_schedule", "art_capacity", "art_capacity_derates",
    "art_demand_scenarios", "art_demand_adjustment", "art_forecast_backtest", "art_forecast_points",
    "art_asset_health", "art_asset_health_metrics", "art_inspection_metrics", "art_inspection_findings",
    "art_recommendations", "art_recsys_metrics", "art_revenue_variance", "art_brief_claims",
    "art_plan_strategy_outcomes", "art_plan_surge_outcomes", "art_capacity_surge_states", "art_site_protection",
    "art_weather_information", "art_service_target", "art_break_even",
)
WORLD_TABLES = ("eval_inspection_truth", "dim_customer", "dim_offer", "fct_interactions")

WHAT_IFS: tuple[dict[str, str], ...] = (
    {"storm_surge_m": "3"},
    PROGRAMS_OFF,
    {"temperature_shift_f": "-3"},
    # Half the default window: it takes about a quarter off how far the scenarios run above actual send-out. Ten
    # years takes off
    # more, but then the plan holds only one weather year per held-out fold.
    {"weather_year_count": "15"},
    {"trend_weather_years": "True"},
)


class ResultsError(Exception):
    """A run failed, so there is nothing truthful to write."""


def write_results(out: Path, data_dir: Path | None, real_dir: Path) -> None:
    """Run the baseline and the what-ifs on the real data in ``real_dir`` and write ``out``.

    ``data_dir`` is where the runs write; None means a temporary folder that is removed afterwards.
    """
    if data_dir is None:
        with tempfile.TemporaryDirectory(prefix="citygate-results-") as temporary:
            write_results(out, Path(temporary), real_dir)
        return

    settings = Settings(data_dir=data_dir.resolve(), seed=DEFAULT_SEED)
    if settings.real_dir.resolve() != real_dir.resolve():
        shutil.copytree(real_dir, settings.real_dir, dirs_exist_ok=True)

    baseline_id = _run(settings, {})
    what_if_ids = [(setting_label(variables), _run(settings, variables)) for variables in WHAT_IFS]

    with Warehouse(settings.warehouse_path, read_only=True) as warehouse:
        baseline = read_run(warehouse, baseline_id)
        what_ifs = [(label, read_run(warehouse, run_id)) for label, run_id in what_if_ids]
        plan_inputs = plan_inputs_of(warehouse, baseline_id)
        baseline = {
            **baseline,
            "eval_uptake_truth": _uptake_truth(baseline, settings.seed),
            "eval_scenario_backtest": _scenario_backtest(warehouse, baseline, [tables for _, tables in what_ifs]),
            "eval_model_value": value_models(warehouse, baseline_id, settings),
            "eval_sensitivity": sensitivity_table(plan_inputs, time_limit_seconds=PLAN_TIME_LIMIT_SECONDS),
            "eval_weather_resamples": _weather_resamples(plan_inputs),
            "eval_plan_backtest": _plan_backtest(warehouse, baseline, baseline_id),
        }
    text = render_results(baseline, what_ifs, benchmark_questions=len(load_questions()))
    out.write_text(text, encoding="utf-8", newline="\n")


def _uptake_truth(tables: Tables, seed: int) -> pd.DataFrame:
    """The simulator's own enrolment probability for every offer the run shows.

    It is computed here from the seed, not stored by the run, so that the recommender never holds the
    answer it is judged against.
    """
    customers, offers = tables["dim_customer"], tables["dim_offer"]
    shown = shown_offers(tables["art_recommendations"], customers)[["customer_id", "offer_id"]]
    # The world's size is part of its draw, so the truth must be drawn at the size the run's world had.
    truth = true_enrolment_probability(seed, shown, n_customers=len(customers), n_offers=len(offers))
    return shown.assign(true_enroll_probability=truth)


def _scenario_backtest(warehouse: Warehouse, baseline: Tables, variants: Sequence[Tables]) -> pd.DataFrame:
    """The past plan years replayed with every weather window that the runs planned with."""
    return scenario_backtest(
        sendout_by_sector(warehouse.query("SELECT date, sector, mmcf FROM fct_sendout_daily")),
        weather_daily(warehouse.query("SELECT date, tavg_f, hdd65 FROM fct_weather_daily")),
        past_plan_starts(pd.Timestamp(baseline["art_supply_plan"]["month"].min()).date()),
        sorted({weather_year_count(tables) for tables in (baseline, *variants)}),
        weather_candidates(baseline["art_forecast_backtest"]),
        sorted({is_trended(tables) for tables in (baseline, *variants)}),
    )


def _plan_backtest(warehouse: Warehouse, baseline: Tables, baseline_id: str) -> pd.DataFrame:
    """Plans for the backtest's past plan years, costed on what happened. See citygate.decision.plan_backtest."""
    decision = decision_of(warehouse, baseline_id)
    reduction = baseline["art_demand_adjustment"].groupby("month")["reduction_mmcf"].sum().sort_index()
    return plan_backtest(
        sendout_by_sector(warehouse.query("SELECT date, sector, mmcf FROM fct_sendout_daily")),
        weather_daily(warehouse.query("SELECT date, tavg_f, hdd65 FROM fct_weather_daily")),
        warehouse.query("SELECT month, citygate_price FROM fct_gas_monthly ORDER BY month"),
        past_plan_starts(decision.months[0]),
        weather_candidates(baseline["art_forecast_backtest"]),
        CurrentSystem(
            decision.terms,
            decision.capacity(stored_reading(warehouse, baseline_id)),
            reduction.to_numpy(),
        ),
        weather_year_count=weather_year_count(baseline),
        time_limit_seconds=PLAN_TIME_LIMIT_SECONDS,
    )


def _weather_resamples(inputs: PlanInputs) -> pd.DataFrame:
    """The value of the stochastic solution and of perfect information on resampled weather years."""
    return bootstrap_weather_value(
        inputs.demand(), inputs.prices, inputs.assumptions(), time_limit_seconds=PLAN_TIME_LIMIT_SECONDS
    )


def _run(settings: Settings, variables: dict[str, str]) -> str:
    name = setting_label(variables) or "baseline"
    try:
        outcome = run_pipeline(settings, DECISION_CYCLE, variables)
    except GraphRunError as error:
        raise ResultsError(f"the {name} run failed: {error}") from error
    if outcome.result.status != "ok":
        raise ResultsError(f"the {name} run failed: {outcome.result.error}")
    return outcome.run.run_id


def read_run(warehouse: Warehouse, run_id: str) -> Tables:
    """The tables RESULTS.md reads, holding only this run's rows where a table keeps several runs."""
    tables = {name: _run_rows(warehouse, name, run_id) for name in RUN_TABLES}
    tables.update({name: warehouse.query(f"SELECT * FROM {name}") for name in WORLD_TABLES})
    return tables


def _run_rows(warehouse: Warehouse, table: str, run_id: str) -> pd.DataFrame:
    # Only a plan that misses the service target writes break-even moves, so no run may have made the table.
    if table == "art_break_even" and not warehouse.has_table(table):
        return pd.DataFrame(columns=list(BREAK_EVEN_COLUMNS))
    return warehouse.query(f"SELECT * FROM {table} WHERE run_id = ?", [run_id])
