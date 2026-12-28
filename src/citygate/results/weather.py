"""Write the scenario bias sentences and "The weather window", about the weather years replayed."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from citygate.decision.planning import OPTIMISED, OUT_OF_SAMPLE_SUFFIX
from citygate.forecast.scenario_backtest import ScenarioBias, scenario_bias
from citygate.report.fmt import joined
from citygate.report.sections_flood import SAME_SERVICE
from citygate.results.backtest import plan_backtest_section
from citygate.results.fmt import above_or_below, markdown_table, month_name, served
from citygate.results.readings import (
    Tables,
    is_trended,
    reference_figure,
    strategy_cost,
    trend_f_per_year,
    weather_year_count,
)


def _run_bias(backtest: pd.DataFrame, tables: Tables) -> ScenarioBias:
    """The backtest of the window and trend setting that the run planned with."""
    return scenario_bias(backtest, weather_year_count(tables), is_trended(tables))


def scenario_bias_sentence(tables: Tables, what_ifs: Sequence[tuple[str, Tables]]) -> str:
    window = weather_year_count(tables)
    measured = _run_bias(tables["eval_scenario_backtest"], tables)
    sentence = (
        f"Rebuilt for the plan years starting {month_name(measured.first_plan_start)} to "
        f"{month_name(measured.last_plan_start)}, each from the send-out and weather before it, the mean of the "
        f"scenarios ran {above_or_below(measured.bias)} the actual monthly send-out on average, and "
        f"{above_or_below(measured.winter_bias)} it in December to February. Given each year's actual weather, "
        f"the same models ran {above_or_below(measured.actual_weather_bias)} it"
    )
    if abs(measured.actual_weather_bias) < abs(measured.bias) / 2:
        sentence += ", so most of the gap comes from the weather years replayed"
    sentence += "."
    if measured.fewest_weather_years < window:
        sentence += (
            f" The earliest of those plan years had only {measured.fewest_weather_years} weather years to replay."
        )
    trended_run = next((run for _, run in what_ifs if is_trended(run)), None)
    if trended_run is not None and not is_trended(tables):
        sentence += _trended_bias_sentences(tables, trended_run)
    return sentence


def _trended_bias_sentences(baseline: Tables, trended_run: Tables) -> str:
    """The same rebuilds with their weather years moved along the trend, and the trend the plan year gets."""
    measured = scenario_bias(baseline["eval_scenario_backtest"], weather_year_count(baseline), trended=True)
    per_decade = 10 * trend_f_per_year(trended_run)
    direction = "rises" if per_decade >= 0 else "falls"
    return (
        " With the weather years of each rebuild moved along a temperature trend fitted to the weather years before "
        f"that plan year, the mean ran {above_or_below(measured.bias)} the actual monthly send-out on average, and "
        f"{above_or_below(measured.winter_bias)} it in December to February. For this plan year, the straight line "
        "through the mean temperature of every complete weather year before it "
        f"{direction} {abs(per_decade):.2f} F a decade. Both sets of figures rest on the same {measured.plan_years} "
        "rebuilt plan years. The trend was tried because of the bias as recorded, on those years, so they do not "
        "test it out of sample."
    )


def weather_window_section(baseline: Tables, what_ifs: Sequence[tuple[str, Tables]]) -> str:
    """Both sides of the weather window, for the runs that changed it or trended it. Empty when none did."""
    weather_replayed = (weather_year_count(baseline), is_trended(baseline))
    others = [
        tables for _, tables in what_ifs
        if (weather_year_count(tables), is_trended(tables)) != weather_replayed
    ]
    if not others:
        return ""
    runs = (baseline, *others)
    return "\n\n".join([
        "### The weather window",
        _same_years_comparison(runs),
        _own_years_comparison(runs),
        plan_backtest_section(baseline["eval_plan_backtest"]),
    ])


def _window_label(tables: Tables, baseline: Tables) -> str:
    label = str(weather_year_count(tables))
    if is_trended(tables):
        label += ", trended"
    return f"{label} (baseline)" if tables is baseline else label


def _same_years_comparison(runs: Sequence[Tables]) -> str:
    """Every window's commitments on the baseline's weather years. ``runs`` starts with the baseline."""
    baseline = runs[0]
    years = weather_year_count(baseline)
    header = ["Weather years fitted", "Expected cost ($M)", "Lowest single case served"]
    rows = [
        [
            _window_label(tables, baseline),
            f"{reference_figure(tables, 'expected_cost_musd'):,.1f}",
            served(reference_figure(tables, "lowest_served_fraction")),
        ]
        for tables in runs
    ]
    note = (
        f"Each plan's commitments are costed on the same {years} weather years, those of the baseline. The baseline "
        "was fitted to all of them, which favours it on cost."
    )
    if any(is_trended(tables) for tables in runs[1:]) and not is_trended(baseline):
        note += " Those years are as recorded, not trended, which favours the baseline over a trended plan."
    return f"{markdown_table(header, rows)}\n\n{note}"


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
            f"{strategy_cost(tables, OPTIMISED + OUT_OF_SAMPLE_SUFFIX):,.1f}",
            served(tables["art_plan_surge_outcomes"]["served_fraction"].min()),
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
    return f"{markdown_table(header, rows)}\n\n{note}"


def _trend_effect_sentence(runs: Sequence[Tables]) -> str:
    """What the trend does to the backtest bias of every window the runs used. Empty when no run is trended."""
    if not any(is_trended(tables) for tables in runs):
        return ""
    backtest = runs[0]["eval_scenario_backtest"]
    windows = sorted({weather_year_count(tables) for tables in runs}, reverse=True)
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
        f" The {weather_year_count(shorter)}-year window leaves out weather year "
        f"{joined([str(year) for year in dropped])}, where the baseline's lowest single case falls."
    )
