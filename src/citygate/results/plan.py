"""Write "The supply plan": the strategy table, the sentences under it and the weather information."""

from __future__ import annotations

import pandas as pd

from citygate.decision.planning import (
    MEAN_WEATHER,
    OPTIMISED,
    OPTIMISED_FIXED_MAINTENANCE,
    OUT_OF_SAMPLE_SUFFIX,
    PERFECT_WEATHER,
    RULE_OF_THUMB,
)
from citygate.decision.weather_uncertainty import weather_uncertainty_sentences
from citygate.report.fmt import joined
from citygate.report.sections_plan import WEATHER_PLAN_LABELS
from citygate.results.fmt import cheaper_than, is_tie, markdown_table, served
from citygate.results.readings import Tables, peaking_months, strategies_by_name, strategy_cost, weather_year_count

STRATEGY_LABELS = {
    OPTIMISED: "Optimised plan",
    OPTIMISED_FIXED_MAINTENANCE: "Optimised plan, usual overhaul dates",
    RULE_OF_THUMB: "Rule of thumb",
}


def strategy_table(tables: Tables) -> str:
    strategies = strategies_by_name(tables)
    rows = []
    for name, label in STRATEGY_LABELS.items():
        if name not in strategies.index:
            continue
        fitted, held_out = strategies.loc[name], strategies.loc[name + OUT_OF_SAMPLE_SUFFIX]
        rows.append([
            label,
            f"{fitted['expected_cost_musd']:,.1f}", f"{held_out['expected_cost_musd']:,.1f}",
            served(fitted["served_fraction"]), served(held_out["served_fraction"]),
        ])
    header = [
        "Strategy", "Expected cost ($M), fitted years", "Expected cost ($M), held-out years",
        "Demand served, fitted years", "Demand served, held-out years",
    ]
    return markdown_table(header, rows)


def saving_sentence(tables: Tables) -> str:
    held_out_rule = strategy_cost(tables, RULE_OF_THUMB + OUT_OF_SAMPLE_SUFFIX)
    held_out = held_out_rule - strategy_cost(tables, OPTIMISED + OUT_OF_SAMPLE_SUFFIX)
    fitted_rule = strategy_cost(tables, RULE_OF_THUMB)
    fitted = fitted_rule - strategy_cost(tables, OPTIMISED)
    return (
        f"The optimised plan costs {cheaper_than(held_out, held_out_rule)} the rule of thumb on held-out weather "
        f"years, and {cheaper_than(fitted)} it on the fitted years."
    )


def weather_information_section(tables: Tables) -> str:
    plans = tables["art_weather_information"].set_index("plan")
    optimised, mean_weather = plans.loc[OPTIMISED], plans.loc[MEAN_WEATHER]
    rows = [
        [label, f"{plans.loc[name, 'expected_cost_musd']:,.1f}", _lowest_case(plans.loc[name])]
        for name, label in WEATHER_PLAN_LABELS.items()
    ]
    table = markdown_table(
        ["Plan", "Expected cost ($M), fitted years", "Lowest single case served, fitted years"], rows
    )
    stochastic_value = mean_weather["expected_cost_musd"] - optimised["expected_cost_musd"]
    foresight_cost = plans.loc[PERFECT_WEATHER, "expected_cost_musd"]
    information_value = optimised["expected_cost_musd"] - foresight_cost
    saving = "less than $0.1M" if is_tie(information_value) else f"${information_value:,.1f}M"
    # Foresight plans each year on its own, so its cost is the same whether a year is fitted or held out.
    held_out_gap = strategy_cost(tables, OPTIMISED + OUT_OF_SAMPLE_SUFFIX) - foresight_cost
    return (
        f"{table}\n\n"
        f"The plan for an average winter is fitted to the mean of the weather years' demand in each month, then "
        f"costed on every year. The optimised plan is expected to cost "
        f"{cheaper_than(stochastic_value, mean_weather['expected_cost_musd'])} it (the value of the stochastic "
        f"solution). The average-winter plan nominates {mean_weather['nominated_mmcf']:,.0f} MMcf of pipeline "
        f"gas over the year against {optimised['nominated_mmcf']:,.0f}, and contracts peaking in "
        f"{_months_of_peaking(_month_count(mean_weather['peaking_months']))} against "
        f"{_month_count(optimised['peaking_months'])}. The optimised plan was chosen on these years, which favours "
        f"it in this comparison.\n\n"
        f"Knowing each weather year before committing, with the storm surge still unknown, would save {saving} a "
        f"year of expected cost on the same years (the expected value of perfect information), and "
        f"${held_out_gap:,.1f}M against the optimised plan's cost on held-out years. Only within the model do these "
        f"figures bound what knowing the weather better is worth. They take these {weather_year_count(tables)} "
        f"years, and the demand the scenarios give them, as the possible ones, though the scenarios run above "
        f"actual send-out. They rest on the assumed surge probabilities. And the plan already sees the whole year's "
        f"demand when it adjusts storage and peaking, so they leave out what a forecast is worth to those "
        f"adjustments.\n\n"
        f"{weather_uncertainty_sentences(tables['art_weather_information'], tables['eval_weather_resamples'])}"
    )


def _lowest_case(plan: pd.Series) -> str:
    lowest = plan["lowest_served_fraction"]
    return "cost only" if pd.isna(lowest) else served(lowest)


def _month_count(listed: str) -> int:
    return len(listed.split(", ")) if listed else 0


def _months_of_peaking(count: int) -> str:
    if count == 1:
        return "1 month"
    return f"{count or 'no'} months"


def peaking_sentence(plan: pd.DataFrame) -> str:
    months = peaking_months(plan)
    return f"It contracts peaking gas in {joined(months)}." if months else "It contracts no peaking gas."
