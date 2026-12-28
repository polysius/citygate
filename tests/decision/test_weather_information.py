"""The solver gaps of the weather-information table, and the bootstrap of the weather years."""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.core.contracts import SupplyPlan
from citygate.decision import planning
from citygate.decision.optimisation import assumptions_from_scenarios, solve_supply_plan
from citygate.decision.planning import MEAN_WEATHER, OPTIMISED, PERFECT_WEATHER, value_weather_information
from citygate.decision.weather_uncertainty import (
    RESAMPLE_COLUMNS,
    bootstrap_weather_value,
    percentile_interval,
    weather_uncertainty_sentences,
)

MONTHS = tuple(date(2026 + (8 + m) // 12, (8 + m) % 12 + 1, 1) for m in range(12))
MONTHLY_MMCF = np.array([6, 10, 22, 33, 40, 34, 25, 15, 9, 6, 5, 5.5]) * 1000
PRICES = np.full(12, 8.0)


def demand_years(n_years: int) -> np.ndarray:
    swing = np.random.default_rng(3).normal(0.0, 0.15, size=(n_years, 1))
    return MONTHLY_MMCF * (1 + swing)


def test_each_row_stores_the_gap_of_the_fit_that_chose_its_commitments(monkeypatch):
    demand = demand_years(4)
    assumptions = assumptions_from_scenarios(demand)

    def stopped_early(scenarios, *args, **kwargs):
        solved = solve_supply_plan(scenarios, *args, **kwargs)
        is_mean_fit = kwargs.get("fixed") is None and len(scenarios) == 1
        return replace(solved, relative_gap=0.02) if is_mean_fit else solved

    monkeypatch.setattr(planning, "solve_supply_plan", stopped_early)
    optimised = replace(solve_supply_plan(demand, PRICES, assumptions), relative_gap=0.01)

    table = value_weather_information(demand, MONTHS, PRICES, assumptions, optimised)

    assert list(table.columns) == list(SupplyPlan.WEATHER_INFORMATION_COLUMNS)
    gaps = table.set_index("plan")["relative_gap"]
    assert gaps[OPTIMISED] == 0.01
    assert gaps[MEAN_WEATHER] == 0.02
    assert pd.isna(gaps[PERFECT_WEATHER])


def test_the_bootstrap_repeats_with_its_seed_and_changes_with_another():
    demand = demand_years(5)
    assumptions = assumptions_from_scenarios(demand)

    first = bootstrap_weather_value(demand, PRICES, assumptions, resamples=8, seed=1)
    again = bootstrap_weather_value(demand, PRICES, assumptions, resamples=8, seed=1)
    other = bootstrap_weather_value(demand, PRICES, assumptions, resamples=8, seed=2)

    assert list(first.columns) == list(RESAMPLE_COLUMNS)
    pd.testing.assert_frame_equal(first, again)
    assert not first.equals(other)
    assert (first["stochastic_solution_value_musd"] > -0.01).all()
    assert (first["perfect_information_value_musd"] > -0.01).all()


def test_identical_weather_years_leave_no_spread_and_nothing_to_learn():
    demand = np.tile(MONTHLY_MMCF, (4, 1))

    resampled = bootstrap_weather_value(demand, PRICES, assumptions_from_scenarios(demand), resamples=3)

    values = resampled[["stochastic_solution_value_musd", "perfect_information_value_musd"]]
    assert values.to_numpy() == pytest.approx(0.0, abs=0.01)


def test_the_interval_leaves_out_a_twentieth_at_each_end():
    assert percentile_interval(pd.Series(np.arange(101.0))) == pytest.approx((5.0, 95.0))


def information(gaps: tuple[float, float] | None = (0.0, 0.0)) -> pd.DataFrame:
    table = pd.DataFrame(
        {"plan": [OPTIMISED, MEAN_WEATHER, PERFECT_WEATHER], "expected_cost_musd": [1000.0, 1020.0, 990.0]}
    )
    if gaps is not None:
        table["relative_gap"] = [*gaps, np.nan]
    return table


def draws(widest_gap: float = 0.0) -> pd.DataFrame:
    return pd.DataFrame({
        "resample": range(101),
        "stochastic_solution_value_musd": np.linspace(10.0, 30.0, 101),
        "perfect_information_value_musd": np.linspace(0.0, 20.0, 101),
        "relative_gap": [widest_gap] + [0.0] * 100,
    })


def test_the_sentences_give_each_estimate_with_its_interval():
    text = weather_uncertainty_sentences(information(), draws())

    assert "101 times" in text
    assert "stochastic solution between $11.0M and $29.0M (estimate $20.0M)" in text
    assert "perfect information between $1.0M and $19.0M (estimate $10.0M)" in text
    assert "does not cover a changing climate" in text
    assert "within 0.0001% of their optimum" in text
    assert "time limit" not in text


def test_the_sentences_say_which_way_a_gap_moves_each_figure():
    text = weather_uncertainty_sentences(information(gaps=(0.001, 0.002)), draws(widest_gap=0.003))

    assert "within 0.100% (about $1.0M)" in text
    assert "stochastic solution may be up to that much higher" in text
    assert "perfect information up to that much lower" in text
    assert "average winter, with a gap of 0.200%" in text
    assert "gaps up to 0.300%" in text


def test_the_sentences_say_when_a_run_stored_no_gap():
    text = weather_uncertainty_sentences(information(gaps=None), draws())

    assert "did not store the solver gaps" in text
