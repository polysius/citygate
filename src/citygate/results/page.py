"""Assemble the whole page: the fixed prose and the call to each section."""

from __future__ import annotations

from collections.abc import Sequence

from citygate.core.settings import DEFAULT_SEED
from citygate.decision.planning import OPTIMISED
from citygate.forecast.promote import MIN_INTERVAL_COVERAGE, MIN_RELATIVE_IMPROVEMENT
from citygate.recsys.domain import HOLDOUT_ONE_IN
from citygate.results.assets import (
    findings_sentence,
    health_sentence,
    health_table,
    inspection_table,
    inspection_value_section,
    maintenance_section,
    turbine_value_section,
)
from citygate.results.break_even import break_even_section
from citygate.results.flood import flood_section
from citygate.results.fmt import month_name
from citygate.results.forecast import forecast_summary, forecast_table
from citygate.results.plan import peaking_sentence, saving_sentence, strategy_table, weather_information_section
from citygate.results.programs import (
    PROGRAMS_OFF,
    holdout_section,
    ranker_sentence,
    recsys_table,
    uptake_error_sentence,
)
from citygate.results.readings import Tables, scenario_totals, setting_label, strategy_cost
from citygate.results.revenue import variance_sentence
from citygate.results.sensitivity import sensitivity_section
from citygate.results.weather import scenario_bias_sentence, weather_window_section
from citygate.results.what_ifs import what_if_table

TEMPLATE = """# Results

<!-- Written by `uv run citygate results`. Do not edit by hand: change src/citygate/results/. -->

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

{break_even}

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


def render_results(baseline: Tables, what_ifs: Sequence[tuple[str, Tables]], benchmark_questions: int) -> str:
    """The text of RESULTS.md. ``what_ifs`` pairs each run's setting, such as ``uptake_scale=0``, with its tables."""
    plan = baseline["art_supply_plan"]
    demand = scenario_totals(baseline)
    adjustment = baseline["art_demand_adjustment"]
    claims = baseline["art_brief_claims"]
    return TEMPLATE.format(
        seed=DEFAULT_SEED,
        first_month=month_name(plan["month"].iloc[0]),
        last_month=month_name(plan["month"].iloc[-1]),
        scenario_count=len(demand),
        demand_low=f"{demand.min():,.0f}",
        demand_high=f"{demand.max():,.0f}",
        demand_mean=f"{demand.mean():,.0f}",
        scenario_bias_sentence=scenario_bias_sentence(baseline, what_ifs),
        strategy_table=strategy_table(baseline),
        saving_sentence=saving_sentence(baseline),
        peaking_sentence=peaking_sentence(plan),
        weather_information=weather_information_section(baseline),
        sensitivity=sensitivity_section(baseline),
        break_even=break_even_section(baseline["eval_break_even"], strategy_cost(baseline, OPTIMISED)),
        maintenance=maintenance_section(baseline),
        flood=flood_section(baseline),
        what_if_table=what_if_table(baseline, what_ifs),
        weather_window=weather_window_section(baseline, what_ifs),
        min_improvement=f"{MIN_RELATIVE_IMPROVEMENT:.0%}",
        min_coverage=f"{MIN_INTERVAL_COVERAGE:.0%}",
        folds=int(baseline["art_forecast_backtest"]["folds"].max()),
        forecast_table=forecast_table(baseline),
        forecast_summary=forecast_summary(baseline),
        health_table=health_table(baseline["art_asset_health_metrics"]),
        health_sentence=health_sentence(baseline),
        turbine_value=turbine_value_section(baseline),
        inspection_table=inspection_table(baseline["art_inspection_metrics"]),
        findings_sentence=findings_sentence(baseline),
        inspection_value=inspection_value_section(baseline),
        customers=f"{len(baseline['dim_customer']):,}",
        offers=f"{len(baseline['dim_offer']):,}",
        events=f"{len(baseline['fct_interactions']):,}",
        recsys_table=recsys_table(baseline["art_recsys_metrics"]),
        ranker_sentence=ranker_sentence(baseline["art_recsys_metrics"]),
        holdout_one_in=HOLDOUT_ONE_IN,
        enrolments=f"{adjustment['expected_enrollments'].sum():,.0f}",
        reduction=f"{adjustment['reduction_mmcf'].sum():,.0f}",
        uptake_error_sentence=uptake_error_sentence(baseline),
        holdout_section=holdout_section(baseline, dict(what_ifs).get(setting_label(PROGRAMS_OFF))),
        variance_sentence=variance_sentence(baseline["art_revenue_variance"]),
        benchmark_questions=benchmark_questions,
        claim_count=len(claims),
        recomputed_claims=int((claims["method"] == "recomputes").sum()),
        read_claims=int((claims["method"] == "reads").sum()),
    )
