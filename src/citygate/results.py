"""Write RESULTS.md from runs of the decision cycle, so that no number in it is copied by hand.

``write_results`` runs the baseline and the what-if runs in a fresh data folder, reads each run's
tables back from the warehouse, and renders them. The rendering is pure functions over DataFrames:
the fixed prose is in ``TEMPLATE``, and every sentence whose truth depends on the data is built
from the data.
"""

from __future__ import annotations

import math
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path

import pandas as pd

from citygate.agent.benchmark import load_questions
from citygate.assets.capacity import OVERHAUL_DAYS, REPAIR_DAYS
from citygate.assets.health import FALSE_ALARM_RATE
from citygate.core.contracts import EVERY_SITE, NO_SITE, RESOURCES
from citygate.core.settings import DEFAULT_SEED, Settings
from citygate.core.warehouse import Warehouse
from citygate.decision.capacity_bound import summarise_capacity_bound
from citygate.decision.nodes import PLAN_TIME_LIMIT_SECONDS
from citygate.decision.plan_backtest import OPTIMISED_TRENDED, CurrentSystem, plan_backtest
from citygate.decision.planning import (
    CEILING_SHORT,
    MEAN_WEATHER,
    NO_PLAN_MEETS,
    OPTIMISED,
    OPTIMISED_FIXED_MAINTENANCE,
    OUT_OF_SAMPLE_SUFFIX,
    PERFECT_WEATHER,
    RULE_OF_THUMB,
    TARGET_MET,
    MovedCommitments,
    commitments_moved_by_flood,
    sites_by_value,
)
from citygate.decision.sensitivity import (
    BASELINE,
    NOMINATION_CHANGE_SHARE,
    PIPELINE_CAPACITY,
    STEP,
    SYNTHETIC,
    sensitivity_table,
)
from citygate.forecast.promote import MIN_INTERVAL_COVERAGE, MIN_RELATIVE_IMPROVEMENT
from citygate.forecast.scenario_backtest import (
    ScenarioBias,
    past_plan_starts,
    scenario_backtest,
    scenario_bias,
)
from citygate.forecast.scenarios import weather_candidates
from citygate.forecast.series import sendout_by_sector, weather_daily
from citygate.graph import GraphRunError
from citygate.model_value import (
    INSPECTION,
    TRUTH,
    TURBINE,
    decision_of,
    plan_inputs_of,
    stored_reading,
    value_models,
)
from citygate.pipeline import DECISION_CYCLE, run_pipeline
from citygate.recsys.domain import HOLDOUT_ONE_IN
from citygate.recsys.holdout_design import HoldoutDesign, compare_holdouts
from citygate.recsys.lift import estimate_lift
from citygate.recsys.synth import true_enrolment_probability
from citygate.recsys.uptake import TOP_OFFERS, offered_customers, shown_offers
from citygate.report.fmt import joined, served_percent
from citygate.report.sections_drivers import DRIFT_LARGE, DRIFT_SMALL
from citygate.report.sections_flood import SAME_SERVICE, storm_is_certain, surge_label
from citygate.report.sections_maintenance import GROSS_SAVING_NOTE
from citygate.report.sections_plan import SERVICE_TARGET, WEATHER_PLAN_LABELS, at_limit_clause, limits_in_words

# The tables a run stamps with its run id, and the tables of the world, which every run shares.
RUN_TABLES = (
    "art_plan_strategies", "art_supply_plan", "art_maintenance_schedule", "art_capacity", "art_capacity_derates",
    "art_demand_scenarios", "art_demand_adjustment", "art_forecast_backtest", "art_forecast_points",
    "art_asset_health", "art_asset_health_metrics", "art_inspection_metrics", "art_inspection_findings",
    "art_recommendations", "art_recsys_metrics", "art_revenue_variance", "art_brief_claims",
    "art_plan_strategy_outcomes", "art_plan_surge_outcomes", "art_capacity_surge_states", "art_site_protection",
    "art_weather_information", "art_service_target",
)
WORLD_TABLES = ("eval_inspection_truth", "dim_customer", "dim_offer", "fct_interactions")

PROGRAMS_OFF = {"uptake_scale": "0"}
# The holdout sizes RESULTS compares, as one customer in so many, always including the current one.
HOLDOUT_SIZES = tuple(sorted({2, HOLDOUT_ONE_IN, 10, 20}))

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

STRATEGY_LABELS = {
    OPTIMISED: "Optimised plan",
    OPTIMISED_FIXED_MAINTENANCE: "Optimised plan, usual overhaul dates",
    RULE_OF_THUMB: "Rule of thumb",
}
MODEL_LABELS = {
    "seasonal_naive": "Seasonal naive",
    "hdd_regression": "HDD regression",
    "gbm_weather": "LightGBM, weather only",
    "gbm": "LightGBM, weather and lags",
    "linear_regression": "Linear regression",
    "gradient_boosting": "Gradient boosting",
    "handcrafted": "Handcrafted (default)",
    "raw_pixel": "Raw pixels (baseline)",
    "colour_histogram": "Colour histogram (baseline)",
    "popularity": "Popularity",
    "recent_popularity": "Recent popularity",
    "item_item_cf": "Item-item CF",
    "als": "ALS",
    "two_stage_ranker": "Two-stage ranker",
    TRUTH: "The truth",
}
PLAN_BACKTEST_LABELS = {
    OPTIMISED: "Optimised plan, weather years as recorded",
    OPTIMISED_TRENDED: "Optimised plan, weather years trended",
    RULE_OF_THUMB: "Rule of thumb",
}
REPORTED_HORIZON_DAYS = 7
# Differences smaller than these are solver noise, not a change in the plan.
SHARE_TOLERANCE = 1e-6
VOLUME_TOLERANCE_MMCF = 0.5
NO_DIFFERENCE_MUSD = 0.05  # cost gaps that would print as $0.0M

Tables = Mapping[str, pd.DataFrame]

TEMPLATE = """# Results

<!-- Written by `uv run citygate results`. Do not edit by hand: change src/citygate/results.py. -->

`uv run citygate results` wrote every number here from one run of the decision cycle on seed {seed} and five
what-if runs, each read back from the warehouse that run wrote. Each section says whether its numbers rest on
real data or on the seeded synthetic world. The numbers the source projects published are in
[docs/PROVENANCE.md](docs/PROVENANCE.md), not here.

To reproduce them, run these commands from the repo root:

```
uv sync
uv run citygate results
```

## The supply plan

Real demand, weather and prices, with synthetic capacity derates, program savings and contract terms.

The plan year runs from {first_month} to {last_month}. The optimiser buys against {scenario_count} weather-year
demand scenarios. Total plan-year demand across them ranges from {demand_low} to {demand_high} MMcf, with a
mean of {demand_mean} MMcf.

{scenario_bias_sentence}

{strategy_table}

Fitted years are the weather years the plan was chosen on. That favours the optimised plan, so the
held-out columns are the fair test: each weather year is costed under commitments made without it.
{saving_sentence} {peaking_sentence}

### Planning for an average winter, and knowing the winter in advance

{weather_information}

## What moves the plan

Real demand, weather and prices, with synthetic contract terms, operating limits, capacity derates, program
savings and surge probabilities.

{sensitivity}

## Maintenance schedule

Synthetic turbines and contract terms, with real prices and demand.

The plan chooses when to do each turbine overhaul that still has slack: inside one month of a window that ends
at the usual date, or on the usual dates.

{maintenance}

## Flood risk

Real demand and weather, with a synthetic coast, assets and storm surge probabilities.

{flood}

## What-if runs

Each run changes one graph variable and reruns the whole decision cycle. Expected cost is of the fitted plan on the
baseline's weather years, so that a run fitted to a different window or to trended years is compared on the same
years. A temperature shift is the exception: it is costed on the shifted years, since those are what it asks about.

{what_if_table}

{weather_window}

## Forecasting

Real data: daily send-out is real monthly EIA deliveries spread over days by real Boston heating degree days.

The backtest has {folds} rolling-origin folds. Each forecast sees send-out only through the last month end on or
before the day it is made, and weather known up to that day. MASE divides each error by the error, on the training
data, of repeating the value of one week before. The seasonal naive forecast repeats the latest known week, which
can be weeks old, so compare a model with its row rather than with 1. The score given the actual weather of the
target days is a diagnostic and plays no part in choosing the champion. The month ahead error forecasts each
calendar month whole from the day before it starts, with the model refitted every third month, and compares it
with the published EIA total.

Models are tried from simplest to most complex. A more complex one takes over only when it lowers the mean
MASE by at least {min_improvement} and its 80% intervals cover at least {min_coverage} of backtest days.

{forecast_table}

{forecast_summary}

## Turbine health

Synthetic: held-out run-to-failure units in the NASA C-MAPSS sensor layout.

{health_table}

{health_sentence}

{turbine_value}

## Inspection search

Synthetic photos. Leave-one-out search on the labelled defect library:

{inspection_table}

{findings_sentence}

{inspection_value}

## Recommendations

Synthetic: {customers} customers, {offers} offers and {events} events. Metrics come from the test window.

{recsys_table}

{ranker_sentence}

Uptake counts only the enrolments that showing an offer causes, measured against a holdout of 1 customer in
{holdout_one_in} who is never shown one. Over the plan year the offers are expected to cause {enrolments} extra
enrolments, scaled to Massachusetts customer counts. They remove {reduction} MMcf of residential demand.

{uptake_error_sentence}{holdout_section}

## Revenue variance

Real data.

{variance_sentence}

## Text-to-SQL agent

The agent has {benchmark_questions} benchmark questions with stored SQL. Offline, it answers a question only
when it means the same as one of them, and declines the rest. That is retrieval of known questions, not a
language model. This run measured no live-model accuracy.

## Brief

The baseline brief makes {claim_count} claims, each with its SQL and value stored. {recomputed_claims}
recompute their value from lower-level rows and {read_claims} read back a stored row.
"""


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
    what_if_ids = [(_label(variables), _run(settings, variables)) for variables in WHAT_IFS]

    with Warehouse(settings.warehouse_path, read_only=True) as warehouse:
        baseline = read_run(warehouse, baseline_id)
        what_ifs = [(label, read_run(warehouse, run_id)) for label, run_id in what_if_ids]
        baseline = {
            **baseline,
            "eval_uptake_truth": _uptake_truth(baseline, settings.seed),
            "eval_scenario_backtest": _scenario_backtest(warehouse, baseline, [tables for _, tables in what_ifs]),
            "eval_model_value": value_models(warehouse, baseline_id, settings),
            "eval_sensitivity": sensitivity_table(
                plan_inputs_of(warehouse, baseline_id), time_limit_seconds=PLAN_TIME_LIMIT_SECONDS
            ),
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
        sorted({_weather_year_count(tables) for tables in (baseline, *variants)}),
        weather_candidates(baseline["art_forecast_backtest"]),
        sorted({_is_trended(tables) for tables in (baseline, *variants)}),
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
        weather_year_count=_weather_year_count(baseline),
        time_limit_seconds=PLAN_TIME_LIMIT_SECONDS,
    )


def _run(settings: Settings, variables: dict[str, str]) -> str:
    name = _label(variables) or "baseline"
    try:
        outcome = run_pipeline(settings, DECISION_CYCLE, variables)
    except GraphRunError as error:
        raise ResultsError(f"the {name} run failed: {error}") from error
    if outcome.result.status != "ok":
        raise ResultsError(f"the {name} run failed: {outcome.result.error}")
    return outcome.run.run_id


def _label(variables: dict[str, str]) -> str:
    return ", ".join(f"{name}={value}" for name, value in variables.items())


def read_run(warehouse: Warehouse, run_id: str) -> Tables:
    """The tables RESULTS.md reads, holding only this run's rows where a table keeps several runs."""
    tables = {name: warehouse.query(f"SELECT * FROM {name} WHERE run_id = ?", [run_id]) for name in RUN_TABLES}
    tables.update({name: warehouse.query(f"SELECT * FROM {name}") for name in WORLD_TABLES})
    return tables


def render_results(baseline: Tables, what_ifs: Sequence[tuple[str, Tables]], benchmark_questions: int) -> str:
    """The text of RESULTS.md. ``what_ifs`` pairs each run's setting, such as ``uptake_scale=0``, with its tables."""
    plan = baseline["art_supply_plan"]
    demand = _scenario_totals(baseline)
    adjustment = baseline["art_demand_adjustment"]
    claims = baseline["art_brief_claims"]
    return TEMPLATE.format(
        seed=DEFAULT_SEED,
        first_month=_month(plan["month"].iloc[0]),
        last_month=_month(plan["month"].iloc[-1]),
        scenario_count=len(demand),
        demand_low=f"{demand.min():,.0f}",
        demand_high=f"{demand.max():,.0f}",
        demand_mean=f"{demand.mean():,.0f}",
        scenario_bias_sentence=_scenario_bias_sentence(baseline, what_ifs),
        strategy_table=_strategy_table(baseline),
        saving_sentence=_saving_sentence(baseline),
        peaking_sentence=_peaking_sentence(plan),
        weather_information=_weather_information_section(baseline),
        sensitivity=_sensitivity_section(baseline),
        maintenance=_maintenance_section(baseline),
        flood=_flood_section(baseline),
        what_if_table=_what_if_table(baseline, what_ifs),
        weather_window=_weather_window_section(baseline, what_ifs),
        min_improvement=f"{MIN_RELATIVE_IMPROVEMENT:.0%}",
        min_coverage=f"{MIN_INTERVAL_COVERAGE:.0%}",
        folds=int(baseline["art_forecast_backtest"]["folds"].max()),
        forecast_table=_forecast_table(baseline),
        forecast_summary=_forecast_summary(baseline),
        health_table=_health_table(baseline["art_asset_health_metrics"]),
        health_sentence=_health_sentence(baseline),
        turbine_value=_turbine_value_section(baseline),
        inspection_table=_inspection_table(baseline["art_inspection_metrics"]),
        findings_sentence=_findings_sentence(baseline),
        inspection_value=_inspection_value_section(baseline),
        customers=f"{len(baseline['dim_customer']):,}",
        offers=f"{len(baseline['dim_offer']):,}",
        events=f"{len(baseline['fct_interactions']):,}",
        recsys_table=_recsys_table(baseline["art_recsys_metrics"]),
        ranker_sentence=_ranker_sentence(baseline["art_recsys_metrics"]),
        holdout_one_in=HOLDOUT_ONE_IN,
        enrolments=f"{adjustment['expected_enrollments'].sum():,.0f}",
        reduction=f"{adjustment['reduction_mmcf'].sum():,.0f}",
        uptake_error_sentence=_uptake_error_sentence(baseline),
        holdout_section=_holdout_section(baseline, dict(what_ifs).get(_label(PROGRAMS_OFF))),
        variance_sentence=_variance_sentence(baseline["art_revenue_variance"]),
        benchmark_questions=benchmark_questions,
        claim_count=len(claims),
        recomputed_claims=int((claims["method"] == "recomputes").sum()),
        read_claims=int((claims["method"] == "reads").sum()),
    )


# --- Formatting --------------------------------------------------------------------------------


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("|" + "".join(f" {cell} |" if cell else " |" for cell in line) for line in lines)


def _month(value: date | pd.Timestamp) -> str:
    return pd.Timestamp(value).strftime("%B %Y")


def _day(value: date | pd.Timestamp) -> str:
    stamp = pd.Timestamp(value)
    return f"{stamp.day} {stamp:%B %Y}"


def _label_of(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def _signed_musd(amount: float) -> str:
    return f"{'+' if amount >= 0 else '-'}${abs(amount):,.1f}M"


def _above_or_below(change: float) -> str:
    return f"{abs(change):.1%} {'above' if change >= 0 else 'below'}"


def _percent_change(amount: float, base: float) -> str:
    return f"{abs(amount) / base:.1%}"


def _is_tie(gap_musd: float) -> bool:
    return abs(gap_musd) < NO_DIFFERENCE_MUSD


def _cheaper_than(gap_musd: float, base_musd: float | None = None) -> str:
    """'$X.XM (P%) less than', 'more than', or 'the same as' when the gap would print as $0.0M."""
    if _is_tie(gap_musd):
        return "the same as"
    percent = f" ({_percent_change(gap_musd, base_musd)})" if base_musd is not None else ""
    return f"${abs(gap_musd):,.1f}M{percent} {'less' if gap_musd > 0 else 'more'} than"


def _change_or_none(amount_musd: float) -> str:
    return "less than $0.1M" if _is_tie(amount_musd) else _signed_musd(amount_musd)


# --- Supply plan and maintenance ---------------------------------------------------------------


def _served(fraction: float) -> str:
    """A served fraction, printed so that a narrow miss never reads as the service target."""
    return served_percent(fraction, SERVICE_TARGET)


def _strategies(tables: Tables) -> pd.DataFrame:
    return tables["art_plan_strategies"].set_index("strategy")


def _cost(tables: Tables, strategy: str) -> float:
    return float(_strategies(tables).loc[strategy, "expected_cost_musd"])


def _strategy_table(tables: Tables) -> str:
    strategies = _strategies(tables)
    rows = []
    for name, label in STRATEGY_LABELS.items():
        if name not in strategies.index:
            continue
        fitted, held_out = strategies.loc[name], strategies.loc[name + OUT_OF_SAMPLE_SUFFIX]
        rows.append([
            label,
            f"{fitted['expected_cost_musd']:,.1f}", f"{held_out['expected_cost_musd']:,.1f}",
            _served(fitted["served_fraction"]), _served(held_out["served_fraction"]),
        ])
    header = [
        "Strategy", "Expected cost ($M), fitted years", "Expected cost ($M), held-out years",
        "Demand served, fitted years", "Demand served, held-out years",
    ]
    return _table(header, rows)


def _saving_sentence(tables: Tables) -> str:
    held_out_rule = _cost(tables, RULE_OF_THUMB + OUT_OF_SAMPLE_SUFFIX)
    held_out = held_out_rule - _cost(tables, OPTIMISED + OUT_OF_SAMPLE_SUFFIX)
    fitted_rule = _cost(tables, RULE_OF_THUMB)
    fitted = fitted_rule - _cost(tables, OPTIMISED)
    return (
        f"The optimised plan costs {_cheaper_than(held_out, held_out_rule)} the rule of thumb on held-out weather "
        f"years, and {_cheaper_than(fitted)} it on the fitted years."
    )


def _weather_information_section(tables: Tables) -> str:
    plans = tables["art_weather_information"].set_index("plan")
    optimised, mean_weather = plans.loc[OPTIMISED], plans.loc[MEAN_WEATHER]
    rows = [
        [label, f"{plans.loc[name, 'expected_cost_musd']:,.1f}", _lowest_case(plans.loc[name])]
        for name, label in WEATHER_PLAN_LABELS.items()
    ]
    table = _table(["Plan", "Expected cost ($M), fitted years", "Lowest single case served, fitted years"], rows)
    stochastic_value = mean_weather["expected_cost_musd"] - optimised["expected_cost_musd"]
    foresight_cost = plans.loc[PERFECT_WEATHER, "expected_cost_musd"]
    information_value = optimised["expected_cost_musd"] - foresight_cost
    saving = "less than $0.1M" if _is_tie(information_value) else f"${information_value:,.1f}M"
    # Foresight plans each year on its own, so its cost is the same whether a year is fitted or held out.
    held_out_gap = _cost(tables, OPTIMISED + OUT_OF_SAMPLE_SUFFIX) - foresight_cost
    return (
        f"{table}\n\n"
        f"The plan for an average winter is fitted to the mean of the weather years' demand in each month, then "
        f"costed on every year. The optimised plan is expected to cost "
        f"{_cheaper_than(stochastic_value, mean_weather['expected_cost_musd'])} it (the value of the stochastic "
        f"solution). The average-winter plan nominates {mean_weather['nominated_mmcf']:,.0f} MMcf of pipeline "
        f"gas over the year against {optimised['nominated_mmcf']:,.0f}, and contracts peaking in "
        f"{_months_of_peaking(_month_count(mean_weather['peaking_months']))} against "
        f"{_month_count(optimised['peaking_months'])}. The optimised plan was chosen on these years, which favours "
        f"it in this comparison.\n\n"
        f"Knowing each weather year before committing, with the storm surge still unknown, would save {saving} a "
        f"year of expected cost on the same years (the expected value of perfect information), and "
        f"${held_out_gap:,.1f}M against the optimised plan's cost on held-out years. Only within the model do these "
        f"figures bound what knowing the weather better is worth. They take these {_weather_year_count(tables)} "
        f"years, and the demand the scenarios give them, as the possible ones, though the scenarios run above "
        f"actual send-out. They rest on the assumed surge probabilities. And the plan already sees the whole year's "
        f"demand when it adjusts storage and peaking, so they leave out what a forecast is worth to those "
        f"adjustments."
    )


def _lowest_case(plan: pd.Series) -> str:
    lowest = plan["lowest_served_fraction"]
    return "cost only" if pd.isna(lowest) else _served(lowest)


def _month_count(listed: str) -> int:
    return len(listed.split(", ")) if listed else 0


def _months_of_peaking(count: int) -> str:
    if count == 1:
        return "1 month"
    return f"{count or 'no'} months"


def _weather_year_count(tables: Tables) -> int:
    return int(tables["art_demand_scenarios"]["scenario"].nunique())


def _trend_f_per_year(tables: Tables) -> float | None:
    """The warming trend the run moved its weather years along, or None when it replayed them as recorded."""
    scenarios = tables["art_demand_scenarios"]
    # Runs made before the trend existed lack the column, or hold nulls where the warehouse added it later.
    if "trend_f_per_year" not in scenarios or scenarios["trend_f_per_year"].isna().all():
        return None
    return float(scenarios["trend_f_per_year"].iloc[0])


def _is_trended(tables: Tables) -> bool:
    return _trend_f_per_year(tables) is not None


def _run_bias(backtest: pd.DataFrame, tables: Tables) -> ScenarioBias:
    """The backtest of the window and trend setting that the run planned with."""
    return scenario_bias(backtest, _weather_year_count(tables), _is_trended(tables))


def _scenario_bias_sentence(tables: Tables, what_ifs: Sequence[tuple[str, Tables]]) -> str:
    window = _weather_year_count(tables)
    measured = _run_bias(tables["eval_scenario_backtest"], tables)
    sentence = (
        f"Rebuilt for the plan years starting {_month(measured.first_plan_start)} to "
        f"{_month(measured.last_plan_start)}, each from the send-out and weather before it, the mean of the scenarios "
        f"ran {_above_or_below(measured.bias)} the actual monthly send-out on average, and "
        f"{_above_or_below(measured.winter_bias)} it in December to February. Given each year's actual weather, "
        f"the same models ran {_above_or_below(measured.actual_weather_bias)} it"
    )
    if abs(measured.actual_weather_bias) < abs(measured.bias) / 2:
        sentence += ", so most of the gap comes from the weather years replayed"
    sentence += "."
    if measured.fewest_weather_years < window:
        sentence += (
            f" The earliest of those plan years had only {measured.fewest_weather_years} weather years to replay."
        )
    trended_run = next((run for _, run in what_ifs if _is_trended(run)), None)
    if trended_run is not None and not _is_trended(tables):
        sentence += _trended_bias_sentences(tables, trended_run)
    return sentence


def _trended_bias_sentences(baseline: Tables, trended_run: Tables) -> str:
    """The same rebuilds with their weather years moved along the trend, and the trend the plan year gets."""
    measured = scenario_bias(baseline["eval_scenario_backtest"], _weather_year_count(baseline), trended=True)
    per_decade = 10 * _trend_f_per_year(trended_run)
    direction = "rises" if per_decade >= 0 else "falls"
    return (
        " With the weather years of each rebuild moved along a temperature trend fitted to the weather years before "
        f"that plan year, the mean ran {_above_or_below(measured.bias)} the actual monthly send-out on average, and "
        f"{_above_or_below(measured.winter_bias)} it in December to February. For this plan year, the straight line "
        "through the mean temperature of every complete weather year before it "
        f"{direction} {abs(per_decade):.2f} F a decade. Both sets of figures rest on the same {measured.plan_years} "
        "rebuilt plan years. The trend was tried because of the bias as recorded, on those years, so they do not "
        "test it out of sample."
    )


def _peaking_months(plan: pd.DataFrame) -> list[str]:
    return [_month(month) for month in plan.loc[plan["peaking_active"].astype(bool), "month"]]


def _peaking_sentence(plan: pd.DataFrame) -> str:
    months = _peaking_months(plan)
    return f"It contracts peaking gas in {joined(months)}." if months else "It contracts no peaking gas."


def _maintenance_section(tables: Tables) -> str:
    schedule = tables["art_maintenance_schedule"]
    if schedule.empty:
        return "No overhaul had a choice of month in this run."
    rows = [
        [
            job.asset_id, f"{_month(job.earliest_month)} to {_month(job.latest_month)}",
            _day(job.rule_start_date), _month(job.chosen_month), "yes" if job.kept_usual_date else "no",
        ]
        for job in schedule.sort_values("asset_id").itertuples()
    ]
    table = _table(["Turbine", "Window", "Usual date", "Chosen month", "On the usual dates"], rows)

    moved = int((~schedule["kept_usual_date"].astype(bool)).sum())
    fitted = _cost(tables, OPTIMISED_FIXED_MAINTENANCE) - _cost(tables, OPTIMISED)
    held_out = (
        _cost(tables, OPTIMISED_FIXED_MAINTENANCE + OUT_OF_SAMPLE_SUFFIX)
        - _cost(tables, OPTIMISED + OUT_OF_SAMPLE_SUFFIX)
    )
    return (
        f"{table}\n\nThe plan moves {moved} of {len(schedule)} overhauls off the usual dates. "
        f"{_maintenance_worth(fitted, held_out)}"
    )


def _maintenance_worth(fitted: float, held_out: float) -> str:
    """What choosing the months saves against the same plan with every overhaul on its usual date."""
    if not _is_tie(fitted) and not _is_tie(held_out) and fitted > 0 and held_out > 0:
        return (
            f"Against the same plan with usual dates, choosing the months saves ${fitted:,.1f}M in sample "
            f"and ${held_out:,.1f}M on held-out weather years. {GROSS_SAVING_NOTE}"
        )
    return (
        f"Against the same plan with usual dates, choosing the months changes expected cost by "
        f"{_change_or_none(-fitted)} in sample and {_change_or_none(-held_out)} on held-out weather years."
    )


# --- Sensitivity -------------------------------------------------------------------------------


def _sensitivity_section(tables: Tables) -> str:
    fits = tables["eval_sensitivity"]
    baseline = fits[fits["input"] == BASELINE].iloc[0]
    moved = _inputs_by_swing(fits, float(baseline["expected_cost_musd"]))
    rows = [
        [
            name, down["source"],
            f"{down['expected_cost_musd']:,.1f}", f"{up['expected_cost_musd']:,.1f}",
            _served(down["lowest_served_fraction"]), _served(up["lowest_served_fraction"]),
            _changed_commitments(down, up),
        ]
        for name, down, up in moved
    ]
    low, high = f"-{STEP:.0%}", f"+{STEP:.0%}"
    header = [
        "Input", "Data", f"Cost at {low} ($M), fitted years", f"Cost at {high} ($M), fitted years",
        f"Lowest single case served at {low}", f"Lowest single case served at {high}", "Commitments changed",
    ]
    lead = (
        f"Each input is moved {STEP:.0%} down and {STEP:.0%} up, the others held, and the optimised plan is fitted "
        f"again. A cost is that of the plan made knowing the moved value, not the cost of having been wrong about "
        f"it. The unmoved plan costs ${baseline['expected_cost_musd']:,.1f}M on the fitted years and serves "
        f"{_served(baseline['lowest_served_fraction'])} in its lowest single case. A {STEP:.0%} move is a probe of "
        "each input, not an estimate of how uncertain it is."
    )
    note = (
        f"A commitment has changed when a month gains or loses peaking, an overhaul changes month or dates, or a "
        f"month's nomination differs by more than {NOMINATION_CHANGE_SHARE:.0%}."
    )
    findings = " ".join(
        sentence for sentence in (
            _largest_swings_sentence(moved, baseline), _both_ways_sentence(moved, baseline),
            _target_flip_sentence(moved, baseline),
        ) if sentence
    )
    return "\n\n".join([lead, _table(header, rows), findings, f"{note}{_gap_note(fits)}"])


def _inputs_by_swing(fits: pd.DataFrame, baseline_cost: float) -> list[tuple[str, pd.Series, pd.Series]]:
    """``(input, row moved down, row moved up)``, the input whose cost moves furthest from the baseline first."""
    moved = [
        (name, rows.iloc[0], rows.iloc[1])
        for name, rows in fits[fits["input"] != BASELINE].sort_values("step").groupby("input", sort=False)
    ]

    def swing(entry) -> float:
        return max(abs(row["expected_cost_musd"] - baseline_cost) for row in entry[1:])

    return sorted(moved, key=lambda entry: (-swing(entry), entry[0]))


def _changed_commitments(down: pd.Series, up: pd.Series) -> str:
    ends = [(f"-{STEP:.0%}", _commitment_changes(down)), (f"+{STEP:.0%}", _commitment_changes(up))]
    return "; ".join(f"{end}: {changes}" for end, changes in ends if changes) or "none"


def _commitment_changes(fit: pd.Series) -> str:
    parts = []
    if fit["peaking_added"]:
        parts.append(f"peaking added in {joined([_month(m) for m in fit['peaking_added']])}")
    if fit["peaking_dropped"]:
        parts.append(f"peaking dropped in {joined([_month(m) for m in fit['peaking_dropped']])}")
    parts += [f"{asset_id} overhaul" for asset_id in fit["overhauls_moved"]]
    months = int(fit["nomination_months_moved"])
    if months:
        parts.append(f"nominations in {months} {'month' if months == 1 else 'months'}")
    return ", ".join(parts)


def _largest_swings_sentence(moved: list, baseline: pd.Series) -> str:
    """The two inputs that move cost most, and the synthetic one that moves it most when neither of them is it."""
    def described(name: str, down: pd.Series, up: pd.Series) -> str:
        changes = [_change_or_none(row["expected_cost_musd"] - baseline["expected_cost_musd"]) for row in (down, up)]
        return f"{name.lower()} ({down['source']}, {changes[0]} at -{STEP:.0%} and {changes[1]} at +{STEP:.0%})"

    largest = moved[:2]
    sentence = f"Cost moves most with {joined([described(*entry) for entry in largest])}."
    if any(down["source"] == SYNTHETIC for _, down, _ in largest):
        return sentence
    synthetic = next((entry for entry in moved if entry[1]["source"] == SYNTHETIC), None)
    if synthetic is None:
        return sentence
    return f"{sentence} Among the synthetic inputs it moves most with {described(*synthetic)}."


def _both_ways_sentence(moved: list, baseline: pd.Series) -> str:
    """The inputs whose cost rises whichever way they move, so the unmoved value is near the cheapest."""
    base_cost = baseline["expected_cost_musd"]
    both_ways = [
        name for name, down, up in moved
        if all(row["expected_cost_musd"] - base_cost >= NO_DIFFERENCE_MUSD for row in (down, up))
    ]
    if not both_ways:
        return ""
    verb = "raises" if len(both_ways) == 1 else "raise"
    names = joined([both_ways[0], *(name.lower() for name in both_ways[1:])])
    sentence = f"{names} {verb} cost whichever way {'it moves' if len(both_ways) == 1 else 'they move'}."
    if PIPELINE_CAPACITY in both_ways:
        sentence += (
            " Less pipeline capacity leaves more demand to storage, peaking or going unserved, and more of it raises "
            "the take-or-pay bill, which is owed on the contracted capacity whether or not the gas is needed."
        )
    return sentence


def _target_flip_sentence(moved: list, baseline: pd.Series) -> str:
    """Which moves carry the lowest single case across the service target."""
    met = baseline["lowest_served_fraction"] >= SERVICE_TARGET
    flips = [
        f"{row['step']:+.0%} {name.lower()}"
        for name, *ends in moved
        for row in ends
        if (row["lowest_served_fraction"] >= SERVICE_TARGET) != met
    ]
    target = f"the {SERVICE_TARGET:.0%} worst-case target (R2)"
    if not flips:
        verdict = "meets" if met else "misses"
        return f"The unmoved plan {verdict} {target}, and none of these moves changes that."
    if met:
        return f"The unmoved plan meets {target}. Each of these moves alone makes it miss: {joined(flips)}."
    return f"The unmoved plan misses {target}. Each of these moves alone makes it meet the target: {joined(flips)}."


def _gap_note(fits: pd.DataFrame) -> str:
    """How far a fit the time limit stopped may sit above its optimum."""
    largest = float(fits["relative_gap"].max())
    if largest == 0:
        return ""
    cost = float(fits.loc[fits["relative_gap"].idxmax(), "expected_cost_musd"])
    return (
        f" The solver's time limit stopped some fits early, up to {largest:.3%} (about ${largest * cost:,.1f}M) "
        "above the optimum, so cost differences of that size may be solver noise."
    )


# --- Flood risk --------------------------------------------------------------------------------


def _flood_section(tables: Tables) -> str:
    premium = float(_strategies(tables).loc[OPTIMISED, "flood_risk_premium_musd"])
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
            _served(outcomes["served_fraction"].min()),
        ]
        for surge_m, outcomes in surges.groupby("surge_m")
    ]
    header = ["Storm surge", "Probability", "Capacity lost", "Lowest share of demand served in any weather year"]
    return _table(header, rows)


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
        f"optimised plan is {_served(lowest_average)}. "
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
    sentence += f"The lowest single case serves {_served(lowest)} of demand, in {in_years} {where}."
    return sentence + _capacity_bound_sentence(surges, lowest)


def _capacity_bound_sentence(surges: pd.DataFrame, lowest: float) -> str:
    """Whether any plan could have served the worst case better, and what the target would take."""
    bound = summarise_capacity_bound(surges, SERVICE_TARGET)
    if bound is None:
        return ""
    ceiling = _served(bound.lowest_served_fraction)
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
        parts.append(f"pipeline nominations in {joined([_month(m) for m in moved.nomination_months])}")
    if moved.peaking_months:
        parts.append(f"peaking contracts in {joined([_month(m) for m in moved.peaking_months])}")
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
            _served(row.lowest_served_fraction),
            "yes" if row.lowest_served_fraction >= SERVICE_TARGET else "no",
        ]
        for row in pd.concat([sites, every_site]).itertuples()
    ]
    header = [
        "Site protected", "Feeds", "Expected plan cost saved a year ($M)",
        "Lowest single case served", f"Meets the {SERVICE_TARGET:.0%} target",
    ]
    return "\n\n".join([
        "### Protecting sites from flood", _protection_lead(sites.iloc[0], storm_certain), _table(header, rows),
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
            _served(row.lowest_served_fraction), f"{row.nominated_mmcf:,.0f}", row.peaking_months,
            row.overhaul_months,
        ])
    header = [
        "Site protected", "R2 met", "Expected cost ($M)", "Change from the optimised plan ($M)",
        "Protection worth under R2 ($M)", "Lowest single case served", "Nominated (MMcf)", "Peaking months",
        "Overhaul months",
    ]
    unprotected = service_target.set_index("asset_id").loc[NO_SITE]
    worth_note = (
        "Protection's worth under R2 is what it takes off the cost of the unprotected row."
        if unprotected["status"] == TARGET_MET
        else "With nothing protected no plan within today's contracts meets R2, so protection's worth under it has no "
        "dollar figure."
    )
    return "\n\n".join([
        "#### What meeting R2 costs",
        f"Each row is the cheapest plan that serves at least {SERVICE_TARGET:.0%} of demand in every fitted weather "
        f"year under every surge state (R2), with the caveats of the table above. {worth_note}",
        _table(header, rows),
    ])


# --- What-if runs ------------------------------------------------------------------------------


def _scenario_totals(tables: Tables) -> pd.Series:
    """Plan-year demand of each weather year, before the efficiency programs."""
    scenarios = tables["art_demand_scenarios"]
    total = scenarios["residential_mmcf"] + scenarios["commercial_mmcf"]
    return total.groupby(scenarios["scenario"]).sum()


def what_moved(baseline: Tables, variant: Tables) -> list[str]:
    """In plain words, every way ``variant``'s inputs and decisions differ from the baseline's."""
    moved = [
        *_capacity_changes(baseline, variant),
        *_flooded_sites(variant),
        *_demand_changes(baseline, variant),
        *_peaking_changes(baseline, variant),
        *_nomination_changes(baseline, variant),
        *_overhaul_changes(baseline, variant),
    ]
    return moved or ["nothing in the plan moved"]


def _capacity_changes(baseline: Tables, variant: Tables) -> list[str]:
    before = baseline["art_capacity"].set_index("month")
    after = variant["art_capacity"].set_index("month")
    changes = []
    for resource in RESOURCES:
        months_by_change: dict[str, list[str]] = {}
        for month in before.index[(before[resource] - after[resource]).abs() > SHARE_TOLERANCE]:
            change = f"from {before.loc[month, resource]:.0%} to {after.loc[month, resource]:.0%}"
            months_by_change.setdefault(change, []).append(_month(month))
        changes += [
            f"{resource} availability goes {change} in {joined(months)}" for change, months in months_by_change.items()
        ]
    return changes


def _flooded_sites(variant: Tables) -> list[str]:
    derates = variant["art_capacity_derates"]
    flooded = derates[derates["reason"] == "flood"].sort_values("month")
    return [
        f"flooding takes out {asset_id} in {joined([_month(month) for month in rows['month']])}"
        for asset_id, rows in flooded.groupby("asset_id")
    ]


def _demand_changes(baseline: Tables, variant: Tables) -> list[str]:
    changes = []
    demand = _scenario_totals(variant).mean() - _scenario_totals(baseline).mean()
    if abs(demand) > VOLUME_TOLERANCE_MMCF:
        verb = "rises" if demand > 0 else "falls"
        changes.append(f"mean plan-year demand before programs {verb} by {abs(demand):,.0f} MMcf")
    before = baseline["art_demand_adjustment"]["reduction_mmcf"].sum()
    after = variant["art_demand_adjustment"]["reduction_mmcf"].sum()
    if abs(after - before) > VOLUME_TOLERANCE_MMCF:
        changes.append(f"the programs remove {after:,.0f} MMcf instead of {before:,.0f} MMcf")
    return changes


def _peaking_changes(baseline: Tables, variant: Tables) -> list[str]:
    before = _peaking_months(baseline["art_supply_plan"])
    after = _peaking_months(variant["art_supply_plan"])
    if before == after:
        return []
    return [f"peaking is contracted in {joined(after) or 'no month'} instead of {joined(before) or 'no month'}"]


def _nomination_changes(baseline: Tables, variant: Tables) -> list[str]:
    before = baseline["art_supply_plan"]["nomination_mmcf"].to_numpy()
    after = variant["art_supply_plan"]["nomination_mmcf"].to_numpy()
    if abs(after - before).max() <= VOLUME_TOLERANCE_MMCF:
        return []
    total = after.sum() - before.sum()
    if abs(total) <= VOLUME_TOLERANCE_MMCF:
        return ["pipeline nominations shift between months"]
    return [f"pipeline nominations {'rise' if total > 0 else 'fall'} by {abs(total):,.0f} MMcf"]


def _overhaul_changes(baseline: Tables, variant: Tables) -> list[str]:
    before_schedule = baseline["art_maintenance_schedule"].set_index("asset_id")
    after_schedule = variant["art_maintenance_schedule"].set_index("asset_id")
    before, after = before_schedule["chosen_month"], after_schedule["chosen_month"]
    changes = []
    for asset_id in sorted(set(before.index) | set(after.index)):
        if asset_id not in after.index:
            changes.append(f"the {asset_id} overhaul is no longer scheduled by the plan")
        elif asset_id not in before.index:
            changes.append(f"the plan now schedules the {asset_id} overhaul in {_month(after[asset_id])}")
        elif _month(before[asset_id]) != _month(after[asset_id]):
            changes.append(
                f"the {asset_id} overhaul moves from {_month(before[asset_id])} to {_month(after[asset_id])}"
            )
        elif before_schedule.loc[asset_id, "kept_usual_date"] != after_schedule.loc[asset_id, "kept_usual_date"]:
            if after_schedule.loc[asset_id, "kept_usual_date"]:
                changes.append(f"the {asset_id} overhaul returns to its usual dates in {_month(after[asset_id])}")
            else:
                changes.append(f"the {asset_id} overhaul leaves its usual dates, staying in {_month(after[asset_id])}")
    return changes


def _reference_figure(tables: Tables, column: str) -> float:
    """A figure of the optimised plan on the default weather window, which every run is scored on."""
    return float(_strategies(tables).loc[OPTIMISED, f"reference_{column}"])


def _what_if_table(baseline: Tables, what_ifs: Sequence[tuple[str, Tables]]) -> str:
    base_cost = _reference_figure(baseline, "expected_cost_musd")
    rows = [["None (baseline)", f"{base_cost:,.1f}", "", ""]]
    for label, tables in what_ifs:
        cost = _reference_figure(tables, "expected_cost_musd")
        moved = "; ".join(what_moved(baseline, tables))
        rows.append([f"`{label}`", f"{cost:,.1f}", f"{cost - base_cost:+,.1f}", moved[0].upper() + moved[1:]])
    return _table(["Variable", "Expected cost ($M)", "Change", "What moved"], rows)


def _weather_window_section(baseline: Tables, what_ifs: Sequence[tuple[str, Tables]]) -> str:
    """Both sides of the weather window, for the runs that changed it or trended it. Empty when none did."""
    weather_replayed = (_weather_year_count(baseline), _is_trended(baseline))
    others = [
        tables for _, tables in what_ifs
        if (_weather_year_count(tables), _is_trended(tables)) != weather_replayed
    ]
    if not others:
        return ""
    runs = (baseline, *others)
    return "\n\n".join([
        "### The weather window",
        _same_years_comparison(runs),
        _own_years_comparison(runs),
        _plan_backtest_section(baseline["eval_plan_backtest"]),
    ])


def _window_label(tables: Tables, baseline: Tables) -> str:
    label = str(_weather_year_count(tables))
    if _is_trended(tables):
        label += ", trended"
    return f"{label} (baseline)" if tables is baseline else label


def _same_years_comparison(runs: Sequence[Tables]) -> str:
    """Every window's commitments on the baseline's weather years. ``runs`` starts with the baseline."""
    baseline = runs[0]
    years = _weather_year_count(baseline)
    header = ["Weather years fitted", "Expected cost ($M)", "Lowest single case served"]
    rows = [
        [
            _window_label(tables, baseline),
            f"{_reference_figure(tables, 'expected_cost_musd'):,.1f}",
            _served(_reference_figure(tables, "lowest_served_fraction")),
        ]
        for tables in runs
    ]
    note = (
        f"Each plan's commitments are costed on the same {years} weather years, those of the baseline. The baseline "
        "was fitted to all of them, which favours it on cost."
    )
    if any(_is_trended(tables) for tables in runs[1:]) and not _is_trended(baseline):
        note += " Those years are as recorded, not trended, which favours the baseline over a trended plan."
    return f"{_table(header, rows)}\n\n{note}"


def _own_years_comparison(runs: Sequence[Tables]) -> str:
    """Every window on the years it replays itself. ``runs`` starts with the baseline."""
    baseline = runs[0]
    backtest = baseline["eval_scenario_backtest"]
    header = [
        "Weather years replayed", "Expected cost ($M), held-out years", "Lowest single case served, fitted years",
        "Scenario mean against actual months",
    ]
    rows = [
        [
            _window_label(tables, baseline),
            f"{_cost(tables, OPTIMISED + OUT_OF_SAMPLE_SUFFIX):,.1f}",
            _served(tables["art_plan_surge_outcomes"]["served_fraction"].min()),
            f"{_run_bias(backtest, tables).bias:+.1%}",
        ]
        for tables in runs
    ]
    note = (
        "Here the rows are judged on different years, each on its own, so their costs and worst cases are not "
        "comparable. Within a row the cost is on held-out years and the lowest case is on the fitted years, so "
        "the two columns are not on one basis. They say what each plan expects. A shorter window replays the "
        "warmer recent years, so its scenarios run closer to actual send-out but prepare the plan for less cold."
    )
    note += _trend_effect_sentence(runs)
    note += "".join(_left_out_sentence(baseline, tables) for tables in runs[1:])
    return f"{_table(header, rows)}\n\n{note}"


def _trend_effect_sentence(runs: Sequence[Tables]) -> str:
    """What the trend does to the backtest bias of every window the runs used. Empty when no run is trended."""
    if not any(_is_trended(tables) for tables in runs):
        return ""
    backtest = runs[0]["eval_scenario_backtest"]
    windows = sorted({_weather_year_count(tables) for tables in runs}, reverse=True)
    changes = [
        f"from {scenario_bias(backtest, window).bias:+.1%} to "
        f"{scenario_bias(backtest, window, trended=True).bias:+.1%} with {window} years"
        for window in windows
    ]
    return (
        " In the backtest, moving the weather years along the trend takes the scenario mean against actual months "
        f"{joined(changes)}."
    )


def _left_out_sentence(baseline: Tables, shorter: Tables) -> str:
    """Whether the shorter window drops the weather year behind the baseline's worst case."""
    surges = baseline["art_plan_surge_outcomes"]
    lowest = surges["served_fraction"].min()
    if lowest >= 1 - SAME_SERVICE:
        return ""
    worst_years = surges.loc[surges["served_fraction"] <= lowest + SAME_SERVICE, "weather_year"]
    replayed = set(shorter["art_demand_scenarios"]["weather_year"])
    dropped = sorted({int(year) for year in worst_years} - replayed)
    if not dropped:
        return ""
    return (
        f" The {_weather_year_count(shorter)}-year window leaves out weather year "
        f"{joined([str(year) for year in dropped])}, where the baseline's lowest single case falls."
    )


def _plan_backtest_section(backtest: pd.DataFrame) -> str:
    """What the plans made for past plan years cost in those years."""
    costs = backtest.pivot(index="plan_start", columns="strategy", values="realised_cost_musd").sort_index()
    years = len(costs)
    intro = (
        f"Each of the {years} plan years starting {_month(costs.index[0])} to {_month(costs.index[-1])} is planned "
        "from the send-out, weather and citygate prices before it: the optimised plan on the weather years as "
        "recorded, the optimised plan on the weather years moved along their trend, and the rule of thumb on the "
        "recorded ones. Each plan's commitments are then costed on that year's actual residential and commercial "
        "send-out, from the real EIA totals, at its actual citygate prices. Only the no-surge state is costed, "
        "because no storm surge is recorded in these years."
    )
    filled = int(backtest.groupby("plan_start")["filled_price_months"].first().sum())
    if filled:
        intro += (
            " Where a month has no published citygate price, its value is interpolated from its neighbours "
            f"(months filled: {filled})."
        )
    return "\n\n".join([
        "#### Plans costed on the years that happened",
        intro,
        _realised_table(backtest, costs),
        f"{_trend_difference_sentence(costs)} {_rule_of_thumb_sentence(backtest, costs)}",
        _plan_backtest_limits(backtest, years),
    ])


def _realised_table(backtest: pd.DataFrame, costs: pd.DataFrame) -> str:
    cheapest = costs.sub(costs.min(axis=1), axis=0).map(_is_tie)
    rows = []
    for name, label in PLAN_BACKTEST_LABELS.items():
        won = [str(pd.Timestamp(start).year) for start in costs.index[cheapest[name]]]
        rows.append([
            label,
            f"{costs[name].mean():,.1f}",
            _served(backtest.loc[backtest["strategy"] == name, "served_fraction"].min()),
            f"{len(won)} of {len(costs)}: {', '.join(won)}" if won else f"0 of {len(costs)}",
        ])
    header = [
        "Strategy", "Mean realised cost ($M a plan year)", "Lowest share of a year's demand served",
        "Plan years with the lowest cost, by starting year",
    ]
    note = "Plans within $0.05M of the cheapest in a year share it."
    return f"{_table(header, rows)}\n\n{note}"


def _trend_difference_sentence(costs: pd.DataFrame) -> str:
    difference = costs[OPTIMISED_TRENDED] - costs[OPTIMISED]
    cheaper = int(((difference < 0) & ~difference.map(_is_tie)).sum())
    dearer = int(((difference > 0) & ~difference.map(_is_tie)).sum())
    ties = len(costs) - cheaper - dearer
    tied = f", with {ties} the same to within $0.05M" if ties else ""
    largest = difference.abs().idxmax()
    return (
        f"On average over the {len(costs)} plan years the trended plan's realised cost was "
        f"{_cheaper_than(-difference.mean(), costs[OPTIMISED].mean())} the as-recorded plan's. It was cheaper in "
        f"{cheaper} of the {len(costs)} years and dearer in {dearer}{tied}. Year by year the difference, trended less "
        f"as recorded, ran from {_signed_musd(difference.min())} to {_signed_musd(difference.max())}. The largest "
        f"single difference is in the plan year starting {_month(largest)}; without that year the average difference "
        f"is {_signed_musd(difference.drop(largest).mean())}."
    )


def _rule_of_thumb_sentence(backtest: pd.DataFrame, costs: pd.DataFrame) -> str:
    """How the as-recorded optimised plan did against the rule of thumb in the years that happened."""
    gap = costs[RULE_OF_THUMB].mean() - costs[OPTIMISED].mean()

    def lowest_served(strategy: str) -> str:
        return _served(backtest.loc[backtest["strategy"] == strategy, "served_fraction"].min())

    return (
        f"The as-recorded optimised plan's realised cost was {_cheaper_than(gap, costs[RULE_OF_THUMB].mean())} the "
        f"rule of thumb's on average, and in its worst year it served {lowest_served(OPTIMISED)} of demand against "
        f"{lowest_served(RULE_OF_THUMB)}."
    )


def _plan_backtest_limits(backtest: pd.DataFrame, years: int) -> str:
    limits = (
        f"These are {years} years, too few to separate a small difference from luck. Supply terms, capacity, "
        "overhaul jobs, surge states and efficiency programs have no history, so every year takes those of the "
        "current plan year, month by month. Costs are in each year's own prices with the current filed fees and "
        "penalty. The adjustments after the commitments see the whole year, which flatters every plan."
    )
    fewest, most = backtest["weather_years"].min(), backtest["weather_years"].max()
    if fewest < most:
        limits += f" The earliest plan years had as few as {fewest} weather years to replay, not {most}."
    widest_gap = backtest["relative_gap"].max()
    if widest_gap > SHARE_TOLERANCE:
        limits += (
            f" The solver stopped at its time limit on some fits, which may then cost up to {widest_gap:.2%} "
            "more than the best plan on their own scenarios."
        )
    return limits


# --- Forecasting -------------------------------------------------------------------------------


def _champion(tables: Tables) -> str:
    return str(tables["art_forecast_points"]["model"].iloc[0])


def _reported_horizon(backtest: pd.DataFrame) -> int:
    horizons = sorted(backtest["horizon_days"].unique())
    return REPORTED_HORIZON_DAYS if REPORTED_HORIZON_DAYS in horizons else int(horizons[0])


def _has_month_ahead_bias(backtest: pd.DataFrame) -> bool:
    """Runs made before the score existed lack the column, or hold nulls where the warehouse added it later."""
    return "month_ahead_bias" in backtest and bool(backtest["month_ahead_bias"].notna().all())


def _forecast_table(tables: Tables) -> str:
    backtest = tables["art_forecast_backtest"]
    horizons = sorted(int(h) for h in backtest["horizon_days"].unique())
    shown = _reported_horizon(backtest)
    champion = _champion(tables)
    has_bias = _has_month_ahead_bias(backtest)
    rows = []
    for model in backtest["model"].unique():
        scores = backtest[backtest["model"] == model].set_index("horizon_days")
        label = _label_of(model) + (" (champion)" if model == champion else "")
        row = [
            label,
            *[f"{scores.loc[horizon, 'mase']:.3f}" for horizon in horizons],
            f"{scores.loc[shown, 'coverage_80']:.3f}",
            f"{scores.loc[shown, 'mase_known_weather']:.3f}",
            f"{scores.loc[shown, 'month_ahead_mape']:.1%}",
        ]
        if has_bias:
            row.append(f"{scores.loc[shown, 'month_ahead_bias']:+.1%}")
        rows.append(row)
    header = [
        "Model",
        *[f"MASE, {horizon} day{'s' if horizon > 1 else ''}" for horizon in horizons],
        f"80% interval coverage, {shown} days",
        f"MASE given actual weather, {shown} days (diagnostic)",
        "Month-ahead error against EIA totals (MAPE)",
    ]
    if has_bias:
        header.append("Month-ahead bias")
    return _table(header, rows)


def _month_ahead_bias_sentence(backtest: pd.DataFrame) -> str:
    """Which models forecast months too high or too low on average. Empty for a run without the score."""
    if not _has_month_ahead_bias(backtest):
        return ""
    biases = backtest.groupby("model", sort=False)["month_ahead_bias"].first()
    high = [f"{_label_of(model)} (by {bias:.1%})" for model, bias in biases.items() if bias > 0]
    low = [f"{_label_of(model)} (by {-bias:.1%})" for model, bias in biases.items() if bias < 0]
    directions = [f"{direction} for {joined(models)}" for direction, models in (("high", high), ("low", low)) if models]
    if not directions:
        return "No model's month-ahead forecasts run high or low on average."
    return f"On average the month-ahead forecasts run {', and '.join(directions)}."


def _forecast_summary(tables: Tables) -> str:
    backtest = tables["art_forecast_backtest"]
    sentences = [_champion_sentence(tables), _month_ahead_bias_sentence(backtest), _drift_sentence(backtest)]
    return " ".join(sentence for sentence in sentences if sentence)


def _champion_sentence(tables: Tables) -> str:
    backtest = tables["art_forecast_backtest"]
    champion = _champion(tables)
    sentence = f"The champion is {_label_of(champion)}."
    if champion == "seasonal_naive":
        return sentence
    mase = backtest.pivot(index="horizon_days", columns="model", values="mase")
    beaten = int((mase[champion] < mase["seasonal_naive"]).sum())
    if beaten == len(mase):
        return f"{sentence} Its MASE is below the seasonal naive forecast at every horizon."
    return f"{sentence} Its MASE is below the seasonal naive forecast at {beaten} of {len(mase)} horizons."


def _drift_sentence(backtest: pd.DataFrame) -> str:
    psi = float(backtest["drift_psi"].iloc[0])
    band = "small" if psi < DRIFT_SMALL else "moderate" if psi < DRIFT_LARGE else "large"
    return (
        "The population stability index of the latest complete heating season's degree days (October to April) "
        f"against earlier heating seasons is {psi:.2f}, which is {band} by the usual bands."
    )


# --- Assets and inspection ---------------------------------------------------------------------


def _health_table(metrics: pd.DataFrame) -> str:
    rows = [
        [_label_of(row.model), f"{row.rmse:.2f}", f"{row.nasa_score:.1f}"]
        for row in metrics.sort_values("rmse").itertuples()
    ]
    return _table(["Model", "RMSE (cycles)", "NASA score"], rows)


def _health_sentence(tables: Tables) -> str:
    health = tables["art_asset_health"]
    derates = tables["art_capacity_derates"]
    movable = set(tables["art_maintenance_schedule"]["asset_id"])
    overdue = set(derates.loc[derates["reason"] == "overhaul", "asset_id"]) - movable
    due = len(movable) + len(overdue)
    sentence = (
        f"{int(health['is_alert'].astype(bool).sum())} of {len(health)} compressor units raise an anomaly alert "
        f"at a {FALSE_ALARM_RATE:.0%} false-alarm rate. {due} are due for overhaul inside the plan year."
    )
    if overdue:
        sentence += f" {len(overdue)} of those are already due, so the plan has no choice of month for them."
    return sentence


def _inspection_table(metrics: pd.DataFrame) -> str:
    rows = [
        [_label_of(row.embedder), f"{row.recall_at_1:.3f}", f"{row.mean_ap:.3f}"] for row in metrics.itertuples()
    ]
    return _table(["Embedder", "Recall@1", "Mean average precision"], rows)


def _scored_findings(tables: Tables) -> tuple[pd.DataFrame, int]:
    """The default embedder's findings beside the truth, and how many of them match it."""
    scored = tables["art_inspection_findings"].merge(tables["eval_inspection_truth"], on="image_id")
    return scored, int((scored["predicted_class"] == scored["true_class"]).sum())


def _findings_sentence(tables: Tables) -> str:
    scored, correct = _scored_findings(tables)
    defects = scored.loc[scored["predicted_class"] != "clean", "predicted_class"].value_counts()
    found = joined([
        f"{count} {name.replace('_', ' ')} photo{'s' if count > 1 else ''}" for name, count in defects.items()
    ])
    return (
        f"The default embedder's classification matches the seeded truth on {correct} of {len(scored)} asset "
        f"photos. It finds {found or 'no defects'}."
    )


# --- What each model's errors cost the plan -----------------------------------------------------


def _views_of(tables: Tables, kind: str) -> pd.DataFrame:
    """The rows of one kind of model, indexed by model."""
    values = tables["eval_model_value"]
    return values[values["kind"] == kind].set_index("model")


def _added_musd(amount: float) -> str:
    return f"{round(amount, 2) + 0.0:+,.2f}"  # adding 0.0 turns -0.0 into 0.0


def _added_money(amount: float) -> str:
    signed = _added_musd(amount)
    return f"{signed[0]}${signed[1:]}M"


def _value_table(views: pd.DataFrame, metric_name: str, metrics: Mapping[str, str]) -> str:
    """``metrics`` holds each model's existing score as printed, in the order of the rows. The truth comes last."""
    rows = [
        [
            _label_of(model), metrics.get(model, ""),
            f"{views.loc[model, 'expected_cost_musd']:,.2f}",
            _added_musd(views.loc[model, "added_cost_musd"]),
            _served(views.loc[model, "lowest_served_fraction"]),
        ]
        for model in (*metrics, TRUTH)
    ]
    header = [
        "Model", metric_name, "Expected cost on true capacity ($M), fitted years", "Added cost against the truth ($M)",
        "Lowest single case served on true capacity",
    ]
    return _table(header, rows)


def _added_costs(views: pd.DataFrame, models: Sequence[str]) -> str:
    return joined([f"{_added_money(views.loc[model, 'added_cost_musd'])} for {_label_of(model)}" for model in models])


def _turbine_value_section(tables: Tables) -> str:
    views = _views_of(tables, TURBINE)
    metrics = tables["art_asset_health_metrics"].sort_values("rmse")
    rmse = {row.model: f"{row.rmse:.2f}" for row in metrics.itertuples()}
    return "\n\n".join([
        "What each model's errors cost the supply plan. Each row plans on that model's remaining lives and costs the "
        "commitments on the true ones, with the inspection findings at the truth in both.",
        _value_table(views, "RMSE (cycles)", rmse),
        "On true capacity the committed nominations and peaking contracts stay, and gas nominated above what the "
        "pipeline can carry is paid for and not received. A chosen overhaul month stays, starting on its first day "
        "or on the usual date if the plan kept that, and a unit that reaches its true end of life first is out "
        f"from then until the overhaul ends. A unit with no overhaul committed is out for {OVERHAUL_DAYS} days "
        "from its true end of life, so a missed failure carries no extra cost for coming unplanned.",
    ])


def _inspection_value_section(tables: Tables) -> str:
    views = _views_of(tables, INSPECTION)
    metrics = tables["art_inspection_metrics"]
    recall = {row.embedder: f"{row.recall_at_1:.3f}" for row in metrics.itertuples()}
    scored, correct = _scored_findings(tables)
    default, *others = recall
    if correct == len(scored) and _added_musd(views.loc[default, "added_cost_musd"]) == _added_musd(0.0):
        result = (
            f"The default embedder matches the truth on all {len(scored)} asset photos, so its added cost is zero. "
            f"The added cost is {_added_costs(views, others)}."
        )
    else:
        result = f"On the fitted years, the added cost against the truth is {_added_costs(views, list(recall))}."
    first = tables["art_supply_plan"].iloc[0]
    return "\n\n".join([
        "What each embedder's errors cost the supply plan. Each row plans on that embedder's findings and costs the "
        "commitments on the true defects, with the turbines' remaining lives at the truth in both.",
        _value_table(views, "Recall@1", recall),
        f"{result} Every repair starts with the plan year and lasts at most {max(REPAIR_DAYS.values())} days, so "
        f"these costs show only what a wrong finding does in {_month(first['month'])}, when the run's plan "
        f"nominates {first['nomination_mmcf']:,.0f} of the {first['pipeline_cap_mmcf']:,.0f} MMcf the pipeline can "
        "carry.",
    ])


# --- Recommendations and revenue ---------------------------------------------------------------


def _recsys_table(metrics: pd.DataFrame) -> str:
    rows = [
        [_label_of(row.model), f"{row.recall_at_10:.4f}", f"{row.ndcg_at_10:.4f}", f"{row.coverage:.3f}"]
        for row in metrics.itertuples()
    ]
    return _table(["Model", "Recall@10", "NDCG@10", "Catalogue coverage"], rows)


def _ranker_sentence(metrics: pd.DataFrame) -> str:
    ndcg = metrics.set_index("model")["ndcg_at_10"]
    best = ndcg.idxmax()
    if best == "popularity":
        return "No model beats popularity on NDCG@10."
    lift = ndcg[best] / ndcg["popularity"] - 1
    return f"By NDCG@10 the best model is {_label_of(best)}, {lift:.0%} above popularity."


def _uptake_error_sentence(tables: Tables) -> str:
    """How far the estimated uptake is from the simulated one, both per offered customer in the sample."""
    customers = tables["dim_customer"]
    offered = len(offered_customers(customers))
    estimate = shown_offers(tables["art_recommendations"], customers)["enroll_probability"].sum() / offered
    truth = tables["eval_uptake_truth"]["true_enroll_probability"].sum() / offered
    error = estimate / truth - 1
    if round(abs(error), 2) == 0:
        verdict = "matches it"
    else:
        verdict = f"is {abs(error):.0%} {'above' if error > 0 else 'below'} it"
    lift = estimate_lift(customers, tables["fct_interactions"])
    holdout_count = f"{lift.holdout_enrolments} enrolment{'s' if lift.holdout_enrolments != 1 else ''}"
    noise = ""
    if math.isfinite(lift.holdout_noise):  # with no lift over the holdout there is no estimate to size
        noise = (
            f"; counting noise in those alone moves the estimate by about {lift.holdout_noise:.0%} "
            "(one standard error)"
        )
    return (
        f"Showing each offered customer their top {TOP_OFFERS} offers is estimated to cause {estimate:.2%} "
        "incremental enrolment (enrolments per offered customer). The simulator's own probabilities put it at "
        f"{truth:.2%}, so the estimate {verdict}. The estimate subtracts the holdout's own enrolment rate, which "
        f"rests on {holdout_count}{noise}."
    )


def _holdout_section(baseline: Tables, programs_off: Tables | None) -> str:
    """What other holdout sizes would cost and how well they would measure. Empty when there is no run without
    programs to price gas with, or no lift to measure."""
    if programs_off is None:
        return ""
    lift = estimate_lift(baseline["dim_customer"], baseline["fct_interactions"])
    reduction = baseline["art_demand_adjustment"]["reduction_mmcf"].sum()
    reduction_removed = reduction - programs_off["art_demand_adjustment"]["reduction_mmcf"].sum()
    if not math.isfinite(lift.holdout_noise) or reduction_removed <= 0:
        return ""
    cost_added = (
        _reference_figure(programs_off, "expected_cost_musd") - _reference_figure(baseline, "expected_cost_musd")
    )
    if cost_added <= 0:
        # Gas the programs remove should cost money to buy back; a run where it did not cannot price the trade.
        return ""
    musd_per_mmcf = cost_added / reduction_removed
    customers = lift.holdout_customers + lift.offered_customers
    designs = compare_holdouts(
        HOLDOUT_SIZES,
        customers=customers,
        offered_rate=lift.offered_enrolments / lift.offered_customers,
        holdout_rate=lift.holdout_enrolments / lift.holdout_customers,
        reduction_mmcf=reduction,
        offered_share=lift.offered_customers / customers,
    )
    rows = [
        [
            f"1 in {design.one_in}" + (" (current)" if design.one_in == HOLDOUT_ONE_IN else ""),
            f"{design.holdout_customers:,.0f}",
            f"{design.relative_standard_error:.0%}",
            f"{design.forgone_reduction_mmcf:,.1f}",
            f"{design.forgone_reduction_mmcf * musd_per_mmcf:,.2f}",
        ]
        for design in designs
    ]
    header = ["Holdout", "Holdout customers", "Relative standard error", "Forgone reduction (MMcf a year)",
              "Value ($M a year)"]
    note = (
        f"Value prices the forgone gas at ${musd_per_mmcf * 1e6:,.0f} per MMcf, a linear approximation from two "
        f"runs, with and without programs. Customers and error are for the {customers:,} residential customers "
        "measured here, while the forgone gas is for all of Massachusetts; the rates are this run's own noisy "
        "estimates, and the binomial error leaves out how far the estimate moves from seed to seed. The error "
        "falls with the square root of the customers measured, so a utility measuring on all its residential "
        "customers would see a far smaller error at every size and could hold out a far smaller share. The "
        f"error at 1 in {HOLDOUT_ONE_IN} is larger than the counting noise quoted above because it also counts the "
        "noise in the offered customers' own rate."
    )
    lead = _holdout_lead(designs, musd_per_mmcf, _reference_figure(baseline, "expected_cost_musd"))
    return "\n\n" + "\n\n".join(["### How big should the holdout be?", lead, _table(header, rows), note])


def _holdout_lead(designs: Sequence[HoldoutDesign], musd_per_mmcf: float, plan_cost_musd: float) -> str:
    """The trade in one sentence: what the biggest holdout compared buys over the current one, and what it costs."""
    current = next(design for design in designs if design.one_in == HOLDOUT_ONE_IN)
    biggest = min(designs, key=lambda design: design.one_in)
    most_at_stake = biggest.forgone_reduction_mmcf * musd_per_mmcf
    return (
        f"Holding out 1 in {biggest.one_in} customers instead of 1 in {current.one_in} would move the uptake "
        f"estimate's relative standard error from {current.relative_standard_error:.0%} to "
        f"{biggest.relative_standard_error:.0%}, and forgo {biggest.forgone_reduction_mmcf:,.1f} MMcf of demand "
        f"reduction a year instead of {current.forgone_reduction_mmcf:,.1f}. The most at stake, "
        f"${most_at_stake:,.2f}M a year, compares with the plan's expected cost of ${plan_cost_musd:,.1f}M."
    )


def _variance_sentence(variance: pd.DataFrame) -> str:
    months = variance["month"]
    total = variance["total_variance_musd"].sum()
    effects = joined([
        f"a {name} effect of {_signed_musd(variance[f'{name}_effect_musd'].sum())}"
        for name in ("weather", "volume", "mix", "price")
    ])
    return (
        f"Revenue from {_month(months.min())} to {_month(months.max())} came in ${abs(total):,.1f}M "
        f"{'above' if total >= 0 else 'below'} a normal-weather forecast. The variance splits into {effects}."
    )
