"""RESULTS.md is written from a run's tables, so its numbers and sentences follow the data."""

from datetime import date
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from citygate import results
from citygate.core.warehouse import Warehouse
from citygate.decision.break_even import BEYOND_LARGEST, FOUND
from citygate.decision.break_even import COLUMNS as BREAK_EVEN_COLUMNS
from citygate.results import run as results_run
from citygate.results.break_even import break_even_section

MONTHS = [date(2026, month, 1) for month in range(9, 13)] + [date(2027, month, 1) for month in range(1, 9)]
JANUARY, FEBRUARY = 4, 5


def _strategies(optimised=(100.0, 110.0), rule=(130.0, 131.0), fixed=(104.0, 116.0), reference=None):
    """``reference`` is the (cost, lowest served) on the default window; by default the fit's own figures."""
    rows = []
    for name, (in_sample, held_out) in (
        ("optimised", optimised), ("rule_of_thumb", rule), ("optimised_fixed_maintenance", fixed)
    ):
        rows.append((name, in_sample, 0.999))
        rows.append((name + "_out_of_sample", held_out, 0.998))
    frame = pd.DataFrame(rows, columns=["strategy", "expected_cost_musd", "served_fraction"])
    fitted = ~frame["strategy"].str.endswith("_out_of_sample")
    cost, lowest = reference or (frame["expected_cost_musd"], 0.91)
    return frame.assign(
        flood_risk_premium_musd=0.41,
        reference_expected_cost_musd=pd.Series(cost, index=frame.index).where(fitted),
        reference_lowest_served_fraction=pd.Series(lowest, index=frame.index).where(fitted),
    )


def _supply_plan(peaking_months=(JANUARY, FEBRUARY), nomination=1000.0):
    return pd.DataFrame({
        "month": MONTHS,
        "nomination_mmcf": [nomination] * 12,
        "peaking_active": [month in peaking_months for month in range(12)],
        "mean_demand_mmcf": [900.0] * 12,
        "pipeline_cap_mmcf": [3000.0] * 12,
        "nomination_without_flood_mmcf": [nomination] * 12,
        "peaking_active_without_flood": [month in peaking_months for month in range(12)],
    })


def _schedule(chosen="2026-11-01", *, kept=False, usual_start=date(2027, 3, 4)):
    return pd.DataFrame({
        "asset_id": ["CS-C-4"],
        "earliest_month": [date(2026, 9, 1)],
        "latest_month": [date(2027, 3, 1)],
        "rule_month": [date(2027, 3, 1)],
        "chosen_month": [date.fromisoformat(chosen)],
        "rule_start_date": [usual_start],
        "kept_usual_date": [kept],
        "chosen_month_without_flood": [date.fromisoformat(chosen)],
        "kept_usual_date_without_flood": [kept],
    })


def _strategy_outcomes(strategies):
    """Two weather years per strategy around its expected cost and service."""
    return pd.DataFrame([
        (row.strategy, year, row.expected_cost_musd + swing, 0.0, row.served_fraction - abs(swing) / 1000)
        for row in strategies.itertuples()
        for year, swing in ((2014, -2.0), (2015, 2.0))
    ], columns=["strategy", "weather_year", "total_cost_musd", "unserved_mmcf", "served_fraction"])


def _surge_outcomes():
    return pd.DataFrame(
        [(2014, 0.0, 0.9, 1.0), (2015, 0.0, 0.9, 0.99), (2014, 3.0, 0.1, 0.98), (2015, 3.0, 0.1, 0.91)],
        columns=["weather_year", "surge_m", "probability", "served_fraction"],
    )


def _surge_states():
    return pd.DataFrame(
        [(0.0, 0.9, month, 0.0, 0.0, 0.0) for month in MONTHS]
        + [(3.0, 0.1, month, 0.0, 0.25 if month == MONTHS[JANUARY] else 0.0, 0.0) for month in MONTHS],
        columns=["surge_m", "probability", "month", "pipeline_lost", "peaking_lost", "storage_lost"],
    )


def _site_protection(value=0.8, lowest=0.985):
    return pd.DataFrame(
        [("LNG-A", "peaking", 99.2, value, lowest), ("every site", None, 99.0, 1.0, 0.99)],
        columns=["asset_id", "resource", "protected_cost_musd", "value_musd", "lowest_served_fraction"],
    )


def _service_target(unprotected_met=True):
    nothing = ("no site", "met", 101.2, 1.2, None, 0.98, 30_000.0, "2027-01", "")
    if not unprotected_met:
        nothing = ("no site", "ceiling_short", None, None, None, None, None, None, None)
    return pd.DataFrame(
        [nothing, ("LNG-A", "met", 100.2, 0.2, 1.0 if unprotected_met else None, 0.985, 29_000.0, "2027-01", "")],
        columns=["asset_id", "status", "expected_cost_musd", "added_cost_musd", "protection_value_musd",
                 "lowest_served_fraction", "nominated_mmcf", "peaking_months", "overhaul_months"],
    )


def _weather_information(mean_cost=104.0, foresight_cost=98.5):
    return pd.DataFrame(
        [
            ("optimised", 100.0, 0.99, 30_000.0, "2027-01, 2027-02", ""),
            ("mean_weather", mean_cost, 0.9, 29_000.0, "2027-01", ""),
            ("perfect_weather_foresight", foresight_cost, None, None, None, None),
        ],
        columns=["plan", "expected_cost_musd", "lowest_served_fraction", "nominated_mmcf", "peaking_months",
                 "overhaul_months"],
    )


def _capacity(january_peaking=1.0):
    peaking = [1.0] * 12
    peaking[JANUARY] = january_peaking
    return pd.DataFrame({"month": MONTHS, "pipeline": 1.0, "peaking": peaking, "storage": 1.0})


def _derates(rows=()):
    return pd.DataFrame(list(rows), columns=["asset_id", "resource", "month", "lost_fraction", "reason"])


def _backtest(count=2, scenario=105.0, actual_weather=100.4, replayed=None, trended=False):
    """Past plan months that all turned out at 100 MMcf."""
    return pd.DataFrame({
        "weather_year_count": count,
        "trended": trended,
        "plan_start": date(2025, 9, 1),
        "month": MONTHS,
        "replayed_years": count if replayed is None else replayed,
        "scenario_mean_mmcf": scenario,
        "actual_weather_mmcf": actual_weather,
        "actual_mmcf": 100.0,
    })


def _plan_backtest(optimised=(1000.0, 1200.0), trended=(998.0, 1210.0), rule=(1010.0, 1190.0)):
    """Two past plan years, costed under each strategy."""
    strategies = {"optimised": optimised, "optimised_trended": trended, "rule_of_thumb": rule}
    return pd.DataFrame([
        (start, name, years, cost, 0.99 if name == "optimised_trended" else 1.0, 0, 0.0)
        for name, costs in strategies.items()
        for start, years, cost in zip((date(2024, 9, 1), date(2025, 9, 1)), (29, 30), costs, strict=True)
    ], columns=[
        "plan_start", "strategy", "weather_years", "realised_cost_musd", "served_fraction", "filled_price_months",
        "relative_gap",
    ])


def _scenarios(shift=0.0, weather_years=(2014, 2015)):
    return pd.DataFrame({
        "scenario": [0, 0, 1, 1],
        "weather_year": np.repeat(weather_years, 2),
        "residential_mmcf": [100.0 + shift, 100.0 + shift, 120.0 + shift, 120.0 + shift],
        "commercial_mmcf": [50.0, 50.0, 60.0, 60.0],
    })


def _model_value(default_added=0.0):
    return pd.DataFrame(
        [
            ("inspection", "handcrafted", 100.0 + default_added, default_added, 0.98),
            ("inspection", "colour_histogram", 100.25, 0.25, 0.97999),
            ("turbine", "gradient_boosting", 100.0, -0.000001, 0.98),
            ("turbine", "linear_regression", 110.42, 10.42, 0.91),
            ("inspection", "truth", 100.0, 0.0, 0.98),
            ("turbine", "truth", 100.0, 0.0, 0.98),
        ],
        columns=["kind", "model", "expected_cost_musd", "added_cost_musd", "lowest_served_fraction"],
    )


def _sensitivity(price_down=0.98, overhauls=()):
    """A baseline at 100 that misses the target, then two inputs, the second with the larger swing."""
    unmoved = ((), (), (), 0, 0.0)
    rows = [
        ("baseline", "", 0.0, 100.0, 0.9796, *unmoved),
        ("Peaking capacity", "synthetic", -0.1, 101.0, 0.97, *unmoved),
        ("Peaking capacity", "synthetic", 0.1, 99.5, 0.985, (MONTHS[JANUARY],), (), overhauls, 2, 0.0),
        ("Citygate price level", "real", -0.1, 92.0, price_down, *unmoved),
        ("Citygate price level", "real", 0.1, 108.0, 0.9796, *unmoved),
    ]
    return pd.DataFrame(rows, columns=[
        "input", "source", "step", "expected_cost_musd", "lowest_served_fraction", "peaking_added",
        "peaking_dropped", "overhauls_moved", "nomination_months_moved", "relative_gap",
    ])


def _weather_resamples():
    """Four draws with no solver gap: the value of the stochastic solution runs from 2 to 8."""
    return pd.DataFrame(
        {"resample": range(4), "stochastic_solution_value_musd": [2.0, 4.0, 6.0, 8.0],
         "perfect_information_value_musd": [1.0, 1.5, 2.0, 2.5], "relative_gap": 0.0},
    )


def _break_even():
    """Pipeline capacity breaks even first; storage was not searched far enough to find a plan."""
    return pd.DataFrame(
        [
            ("Peaking capacity", "synthetic", "up", 0.066, 0.066, 99.0, -1.0, 0.0, FOUND),
            ("Pipeline capacity", "synthetic", "up", 0.003, 0.004, 101.25, 1.25, 0.0, FOUND),
            ("Storage capacity", "synthetic", "up", np.nan, np.nan, np.nan, np.nan, np.nan, BEYOND_LARGEST),
        ],
        columns=list(BREAK_EVEN_COLUMNS),
    )


def _tables(**replaced):
    tables = {
        "art_plan_strategies": _strategies(),
        "art_plan_strategy_outcomes": _strategy_outcomes(_strategies()),
        "art_plan_surge_outcomes": _surge_outcomes(),
        "art_capacity_surge_states": _surge_states(),
        "art_site_protection": _site_protection(),
        "art_service_target": _service_target(),
        "art_weather_information": _weather_information(),
        "art_supply_plan": _supply_plan(),
        "art_maintenance_schedule": _schedule(),
        "art_capacity": _capacity(),
        "art_capacity_derates": _derates(),
        "art_demand_scenarios": _scenarios(),
        "eval_scenario_backtest": _backtest(),
        "eval_plan_backtest": _plan_backtest(),
        "art_demand_adjustment": pd.DataFrame(
            {"month": MONTHS, "expected_enrollments": 10.0, "reduction_mmcf": 5.0}
        ),
        "art_forecast_backtest": pd.DataFrame([
            {
                "model": model, "horizon_days": horizon, "mase": mase, "coverage_80": 0.75, "folds": 6,
                "mase_known_weather": known, "month_ahead_mape": mape, "month_ahead_bias": bias, "drift_psi": 0.71,
            }
            for model, mase, known, mape, bias in (
                ("seasonal_naive", 1.03, 1.03, 0.258, -0.012), ("hdd_regression", 0.87, 0.39, 0.184, 0.091)
            )
            for horizon in (1, 7, 30)
        ]),
        "art_forecast_points": pd.DataFrame({"model": ["hdd_regression"] * 3}),
        "art_asset_health": pd.DataFrame({"asset_id": ["CS-C-4", "CS-N-1"], "is_alert": [True, False]}),
        "art_asset_health_metrics": pd.DataFrame(
            {"model": ["linear_regression", "gradient_boosting"], "rmse": [11.53, 9.23], "nasa_score": [410.0, 294.2]}
        ),
        "art_inspection_metrics": pd.DataFrame({
            "embedder": ["handcrafted", "colour_histogram"], "recall_at_1": [0.975, 0.613], "mean_ap": [0.59, 0.33],
        }),
        "art_inspection_findings": pd.DataFrame({
            "image_id": ["p1", "p2", "p3"], "predicted_class": ["clean", "crack", "clean"],
        }),
        "eval_inspection_truth": pd.DataFrame({"image_id": ["p1", "p2", "p3"], "true_class": ["clean", "crack",
                                                                                            "pitting"]}),
        "art_recommendations": pd.DataFrame({
            "customer_id": ["C00001", "C00002"], "offer_id": "O0001", "rank": 1, "enroll_probability": [0.012, 0.012],
        }),
        "eval_uptake_truth": pd.DataFrame({"true_enroll_probability": [0.02, 0.01]}),
        "eval_model_value": _model_value(),
        "eval_sensitivity": _sensitivity(price_down=0.9796),
        "art_break_even": _break_even(),
        "eval_weather_resamples": _weather_resamples(),
        "art_recsys_metrics": pd.DataFrame({
            "model": ["popularity", "two_stage_ranker"], "recall_at_10": [0.2, 0.3],
            "ndcg_at_10": [0.100, 0.125], "coverage": [0.15, 0.32],
        }),
        "art_revenue_variance": pd.DataFrame({
            "month": MONTHS, "weather_effect_musd": 10.0, "volume_effect_musd": -5.0,
            "mix_effect_musd": 1.0, "price_effect_musd": 4.0, "total_variance_musd": 10.0,
        }),
        "art_brief_claims": pd.DataFrame({"method": ["recomputes", "reads", "reads"]}),
        # C00004, C00016 and C00027 fall in the holdout and one of them enrols; both offered customers enrol.
        "dim_customer": pd.DataFrame({
            "customer_id": ["C00001", "C00002", "C00004", "C00016", "C00027"], "segment": "residential",
        }),
        "dim_offer": pd.DataFrame({"offer_id": ["o", "p"]}),
        "fct_interactions": pd.DataFrame({
            "customer_id": ["C00004", "C00001", "C00001", "C00002", "C00002"],
            "offer_id": ["o", "o", "o", "p", "p"],
            "event": ["enroll", "click", "enroll", "click", "enroll"],
            "ts": pd.to_datetime(["2026-01-05", "2026-01-10", "2026-01-12", "2026-03-01", "2026-03-04"]),
        }),
    }
    tables.update(replaced)
    return tables


def _render(baseline=None, what_ifs=()):
    return results.render_results(baseline or _tables(), list(what_ifs), benchmark_questions=28)


def _flat(text):
    return " ".join(text.split())


def test_the_average_winter_plan_and_perfect_foresight_are_reported_on_the_fitted_years():
    text = _flat(_render())

    assert "| Plan for an average winter | 104.0 | 90.0% |" in text
    assert "| Perfect weather foresight | 98.5 | cost only |" in text
    assert "The optimised plan is expected to cost $4.0M (3.8%) less than it" in text
    assert "would save $1.5M a year" in text
    # Foresight costs the same in or out of sample, so the held-out gap is against the held-out cost of 110.0.
    assert "and $11.5M against the optimised plan's cost on held-out years" in text
    assert "Only within the model do these figures bound what knowing the weather better is worth." in text
    assert "No weather forecast could save" not in text
    assert "contracts peaking in 1 months against 2" not in text
    assert "contracts peaking in 1 month against 2" in text


def test_the_supply_plan_table_has_in_sample_and_held_out_costs_for_every_strategy():
    text = _render()

    assert "| Optimised plan | 100.0 | 110.0 |" in text
    assert "| Optimised plan, usual overhaul dates | 104.0 | 116.0 |" in text
    assert "| Rule of thumb | 130.0 | 131.0 |" in text
    assert "$21.0M (16.0%) less than the rule of thumb on held-out weather years" in _flat(text)


def test_the_saving_sentence_says_more_when_the_optimised_plan_costs_more():
    text = _render(_tables(art_plan_strategies=_strategies(optimised=(140.0, 141.0))))

    assert "$10.0M (7.6%) more than the rule of thumb on held-out weather years" in _flat(text)


def test_a_cost_gap_smaller_than_the_printed_precision_reads_as_the_same_cost():
    strategies = _strategies(optimised=(130.02, 131.03), fixed=(130.0, 131.0))
    text = _flat(_render(_tables(art_plan_strategies=strategies)))

    assert "costs the same as the rule of thumb on held-out weather years" in text
    assert "$0.0M" not in text


@pytest.mark.parametrize(
    ("months", "sentence"),
    [
        ((JANUARY, FEBRUARY), "It contracts peaking gas in January 2027 and February 2027."),
        ((JANUARY,), "It contracts peaking gas in January 2027."),
        ((), "It contracts no peaking gas."),
    ],
)
def test_the_peaking_sentence_names_the_contracted_months(months, sentence):
    assert sentence in _flat(_render(_tables(art_supply_plan=_supply_plan(months))))


def test_the_maintenance_schedule_shows_the_move_and_what_it_is_worth():
    text = _flat(_render())

    assert "| CS-C-4 | September 2026 to March 2027 | 4 March 2027 | November 2026 | no |" in text
    assert "moves 1 of 1 overhauls off the usual dates" in text
    assert "saves $4.0M in sample and $6.0M on held-out weather years" in text


def test_a_move_inside_the_usual_month_is_counted_as_a_move():
    december = date(2026, 12, 1)
    schedule = _schedule(chosen="2026-12-01", usual_start=date(2026, 12, 26)).assign(
        earliest_month=december, latest_month=december, rule_month=december,
    )

    text = _flat(_render(_tables(art_maintenance_schedule=schedule)))

    assert "| CS-C-4 | December 2026 to December 2026 | 26 December 2026 | December 2026 | no |" in text
    assert "moves 1 of 1 overhauls off the usual dates" in text


def test_a_what_if_that_moves_an_overhaul_inside_its_month_says_so():
    kept = _tables(art_maintenance_schedule=_schedule(chosen="2027-03-01", kept=True))
    moved = _tables(art_maintenance_schedule=_schedule(chosen="2027-03-01"))

    assert results.what_moved(kept, moved) == [
        "the CS-C-4 overhaul leaves its usual dates, staying in March 2027"
    ]
    assert results.what_moved(moved, kept) == ["the CS-C-4 overhaul returns to its usual dates in March 2027"]


def test_the_flood_section_reports_the_premium_the_surge_states_and_the_worst_case():
    text = _flat(_render())

    assert "adds $0.41M to the expected cost of the optimised plan" in text
    assert "| No surge | 90% | none | 99.0% |" in text
    assert "| 3 m surge | 10% | 25% of peaking | 91.0% |" in text
    assert "assumptions of the twin, not measured" in text
    assert "averages over the surge states" in text
    assert "91.0% of demand, in weather year 2015 with a 3 m surge" in text
    assert "Flood risk changed none of the optimised plan's commitments" in text


def _surge_outcomes_with_ceiling(worst_case_ceiling):
    """The usual surge outcomes, served as well as capacity allows but for the given worst case."""
    cases = _surge_outcomes()
    ceiling = cases["served_fraction"].where(cases["served_fraction"] > 0.91, worst_case_ceiling)
    return cases.assign(
        capacity_bound_served_fraction=ceiling,
        capacity_bound_unserved_mmcf=(1 - ceiling) * 1000.0,
        capacity_bound_limits="peaking",
    )


@pytest.mark.parametrize(
    ("ceiling", "sentence"),
    [
        (0.91, "No commitment could serve more than 91.0% in the worst case, which the optimised plan reaches, "
               "and reaching 98% needs 70 MMcf more gas in the months that run short; in that case peaking is at "
               "its limit, and more of it would serve more."),
        (0.95, "No commitment could serve more than 95.0% in the worst case, above the optimised plan's worst "
               "case, and reaching 98% needs 30 MMcf more"),
        (0.985, "The most that could be served in the worst case is 98.0%, so capacity does not rule out"),
    ],
)
def test_the_flood_section_says_whether_capacity_rules_out_the_target(ceiling, sentence):
    text = _flat(_render(_tables(art_plan_surge_outcomes=_surge_outcomes_with_ceiling(ceiling))))

    assert sentence in text


def test_surge_states_tied_for_the_worst_case_read_as_alternatives():
    tied = pd.DataFrame(
        [(2014, 0.0, 0.86, 1.0), (2014, 2.0, 0.03, 0.95), (2014, 3.0, 0.01, 0.95), (2015, 3.0, 0.01, 0.95)],
        columns=["weather_year", "surge_m", "probability", "served_fraction"],
    )
    text = _flat(_render(_tables(art_plan_surge_outcomes=tied)))

    assert "in weather years 2014 and 2015 with either a 2 m surge or a 3 m surge." in text


def test_the_flood_section_names_the_commitments_flood_risk_moved():
    plan = _supply_plan()
    plan.loc[JANUARY, "peaking_active_without_flood"] = False
    plan.loc[FEBRUARY, "nomination_without_flood_mmcf"] += 50.0
    schedule = _schedule().assign(chosen_month_without_flood=date(2026, 10, 1))

    text = _flat(_render(_tables(art_supply_plan=plan, art_maintenance_schedule=schedule)))

    assert (
        "Flood risk changed these commitments of the optimised plan: pipeline nominations in February 2027; "
        "peaking contracts in January 2027; the timing of the CS-C-4 overhaul."
    ) in text


def test_the_forecast_section_names_the_champion_and_both_kinds_of_error():
    text = _flat(_render())

    assert "send-out only through the last month end on or before the day it is made" in text
    assert "repeats the latest known week" in text
    assert "The champion is HDD regression." in text
    assert "lowers the mean MASE by at least 5%" in text
    assert "| HDD regression (champion) | 0.870 | 0.870 | 0.870 | 0.750 | 0.390 | 18.4% | +9.1% |" in text
    assert "0.71" in text


def test_the_forecast_section_says_which_way_the_month_ahead_forecasts_lean():
    text = _flat(_render())

    assert "| Month-ahead bias |" in text
    assert (
        "On average the month-ahead forecasts run high for HDD regression (by 9.1%), "
        "and low for Seasonal naive (by 1.2%)."
    ) in text


@pytest.mark.parametrize("older_run", ["no column", "null column"])
def test_a_run_without_the_month_ahead_bias_still_renders(older_run):
    backtest = _tables()["art_forecast_backtest"]
    backtest = (
        backtest.drop(columns="month_ahead_bias") if older_run == "no column"
        else backtest.assign(month_ahead_bias=float("nan"))
    )

    text = _flat(_render(_tables(art_forecast_backtest=backtest)))

    assert "| 0.390 | 18.4% |" in text
    assert "Month-ahead bias" not in text
    assert "month-ahead forecasts run" not in text


def test_the_inspection_section_counts_the_findings_the_truth_contradicts():
    text = _flat(_render())

    assert "matches the seeded truth on 2 of 3 asset photos" in text
    assert "| Colour histogram (baseline) | 0.613 | 0.330 |" in text


def test_the_turbine_section_costs_each_model_on_true_capacity():
    text = _flat(_render())

    assert "| Gradient boosting | 9.23 | 100.00 | +0.00 | 98.0% |" in text
    assert "| Linear regression | 11.53 | 110.42 | +10.42 | 91.0% |" in text
    assert "| The truth | | 100.00 | +0.00 | 98.0% |" in text
    # The table carries the added costs; no sentence repeats them.
    assert "the added cost against the truth is +$0.00M for Gradient boosting" not in text
    assert "a unit that reaches its true end of life first is out from then" in text


def test_the_inspection_section_says_plainly_that_a_faultless_default_adds_no_cost():
    all_correct = pd.DataFrame({"image_id": ["p1", "p2", "p3"], "true_class": ["clean", "crack", "clean"]})
    text = _flat(_render(_tables(eval_inspection_truth=all_correct)))

    assert "matches the truth on all 3 asset photos, so its added cost is zero. The added cost is +$0.25M for" in text
    assert "in September 2026, when the run's plan nominates 1,000 of the 3,000 MMcf" in text
    assert "| Handcrafted (default) | 0.975 | 100.00 | +0.00 | 98.0% |" in text
    # A served fraction just short of the target does not print as the target.
    assert "| Colour histogram (baseline) | 0.613 | 100.25 | +0.25 | 97.999% |" in text


def test_a_default_embedder_with_errors_is_reported_with_its_added_cost():
    text = _flat(_render(_tables(eval_model_value=_model_value(default_added=1.5))))

    assert "so its added cost is zero" not in text
    assert "+$1.50M for Handcrafted (default)" in text


@pytest.mark.parametrize(
    ("probability", "comparison"), [(0.012, "is 20% below it"), (0.018, "is 20% above it"), (0.015, "matches it")]
)
def test_the_uptake_sentence_reports_the_estimate_the_truth_and_the_error(probability, comparison):
    recommendations = _tables()["art_recommendations"].assign(enroll_probability=probability)

    text = _flat(_render(_tables(art_recommendations=recommendations)))

    assert f"estimated to cause {probability:.2%} incremental enrolment" in text
    assert f"put it at 1.50%, so the estimate {comparison}." in text
    # Extra enrolments 2 - 2/3 = 4/3; one holdout enrolment scaled by 2/3 gives a standard error of 2/3, half.
    assert "which rests on 1 enrolment; counting noise in those alone moves the estimate by about 50%" in text


def _programs_off(cost=101.2):
    """The run without programs: nothing removed, and the plan costs more for it."""
    return _tables(
        art_plan_strategies=_strategies(optimised=(cost, cost)),
        art_demand_adjustment=pd.DataFrame({"month": MONTHS, "expected_enrollments": 0.0, "reduction_mmcf": 0.0}),
    )


def test_the_holdout_table_weighs_precision_against_the_gas_the_holdout_keeps():
    text = _flat(_render(what_ifs=[("uptake_scale=0", _programs_off())]))

    # Holdout 1 of 3 enrol, offered 2 of 2, so 60 MMcf removed with 2 of 5 shown offers is 150 MMcf per whole
    # population. $1.2M more without the 60 MMcf is $0.02M per MMcf.
    assert "### How big should the holdout be?" in text
    assert "| 1 in 2 | 2 | 45% | 75.0 | 1.50 |" in text
    assert "| 1 in 5 (current) | 1 | 71% | 30.0 | 0.60 |" in text
    assert "| 1 in 20 |" in text
    assert "$20,000 per MMcf, a linear approximation from two runs" in text
    assert (
        "Holding out 1 in 2 customers instead of 1 in 5 would move the uptake estimate's relative standard error "
        "from 71% to 45%, and forgo 75.0 MMcf of demand reduction a year instead of 30.0."
    ) in text
    assert "a utility measuring on all its residential customers would see a far smaller error" in text


def test_there_is_no_holdout_table_when_the_run_without_programs_costs_no_more():
    # Gas the programs remove costs nothing to buy back here, so the trade has no price.
    text = _render(what_ifs=[("uptake_scale=0", _programs_off(cost=100.0))])

    assert "How big should the holdout be?" not in text


def test_there_is_no_holdout_table_without_a_run_without_programs_to_price_it():
    assert "How big should the holdout be?" not in _render()


def test_the_brief_section_separates_recomputed_claims_from_read_ones():
    text = _flat(_render())

    assert "makes 3 claims" in text
    assert "1 recompute their value from lower-level rows and 2 read back a stored row" in text


def test_the_agent_section_counts_the_benchmark_and_says_it_declines_the_rest():
    text = _flat(_render())

    assert "28 benchmark questions" in text
    assert "declines" in text


def test_a_flood_run_reports_the_capacity_lost_and_the_site():
    stormy = _tables(
        art_plan_strategies=_strategies(optimised=(109.0, 119.0)),
        art_capacity=_capacity(january_peaking=0.4),
        art_capacity_derates=_derates([("LNG-A", "peaking", MONTHS[JANUARY], 1.0, "flood")]),
    )

    moved = results.what_moved(_tables(), stormy)

    assert "peaking availability goes from 100% to 40% in January 2027" in moved
    assert "flooding takes out LNG-A in January 2027" in moved
    assert "| `storm_surge_m=3` | 109.0 | +9.0 |" in _render(what_ifs=[("storm_surge_m=3", stormy)])


def test_months_that_lose_the_same_capacity_are_reported_together():
    capacity = _capacity(january_peaking=0.4)
    capacity.loc[FEBRUARY, "peaking"] = 0.4

    moved = results.what_moved(_tables(), _tables(art_capacity=capacity))

    assert moved == ["peaking availability goes from 100% to 40% in January 2027 and February 2027"]


def test_a_run_without_programs_reports_the_demand_they_no_longer_remove():
    without = _tables(art_demand_adjustment=pd.DataFrame(
        {"month": MONTHS, "expected_enrollments": 0.0, "reduction_mmcf": 0.0}
    ))

    assert "the programs remove 0 MMcf instead of 60 MMcf" in results.what_moved(_tables(), without)


def test_a_colder_run_reports_demand_peaking_months_and_moved_overhauls():
    colder = _tables(
        art_demand_scenarios=_scenarios(shift=10.0),
        art_supply_plan=_supply_plan(peaking_months=(JANUARY,), nomination=1100.0),
        art_maintenance_schedule=_schedule(chosen="2026-10-01"),
    )

    moved = results.what_moved(_tables(), colder)

    assert "mean plan-year demand before programs rises by 20 MMcf" in moved
    assert "peaking is contracted in January 2027 instead of January 2027 and February 2027" in moved
    assert "the CS-C-4 overhaul moves from November 2026 to October 2026" in moved
    assert "pipeline nominations rise by 1,200 MMcf" in moved


def test_a_run_that_changes_nothing_says_so():
    assert results.what_moved(_tables(), _tables()) == ["nothing in the plan moved"]


@pytest.mark.parametrize(
    ("scenario", "direction"), [(105.0, "5.0% above"), (97.0, "3.0% below")]
)
def test_the_scenario_bias_sentence_reports_the_sign_of_the_backtest(scenario, direction):
    text = _flat(_render(_tables(eval_scenario_backtest=_backtest(scenario=scenario))))

    assert "plan years starting September 2025 to September 2025" in text
    assert f"ran {direction} the actual monthly send-out on average, and {direction} it in December" in text
    assert "the same models ran 0.4% above it, so most of the gap comes from the weather years replayed." in text


def test_a_bias_the_actual_weather_does_not_remove_is_not_blamed_on_the_weather_years():
    text = _flat(_render(_tables(eval_scenario_backtest=_backtest(actual_weather=104.0, replayed=1))))

    assert "comes from the weather years replayed" not in text
    assert "The earliest of those plan years had only 1 weather years to replay." in text


def _window_run(weather_years):
    return _tables(
        art_plan_strategies=_strategies(optimised=(98.0, 101.5), reference=(100.3, 0.90)),
        art_demand_scenarios=_scenarios(weather_years=weather_years).query("scenario == 0"),
    )


def test_the_weather_window_table_shows_cost_worst_case_and_bias_of_each_window():
    backtest = pd.concat([_backtest(count=2), _backtest(count=1, scenario=103.0)])

    text = _render(_tables(eval_scenario_backtest=backtest), [("weather_year_count=1", _window_run((2014, 2014)))])

    assert "| 2 (baseline) | 110.0 | 91.0% | +5.0% |" in text
    assert "| 1 | 101.5 | 91.0% | +3.0% |" in text
    assert "The 1-year window leaves out weather year 2015, where the baseline's lowest single case falls." in text
    assert "A shorter window replays the warmer recent years" in text
    assert "warm bias" not in text


def test_a_shorter_window_is_compared_with_the_baseline_on_the_same_years_first():
    backtest = pd.concat([_backtest(count=2), _backtest(count=1)])

    text = _render(_tables(eval_scenario_backtest=backtest), [("weather_year_count=1", _window_run((2014, 2014)))])

    same_years = text.index("| 2 (baseline) | 100.0 | 91.0% |")
    assert same_years < text.index("| 1 | 100.3 | 90.0% |") < text.index("| 1 | 101.5 |")
    assert "costed on the same 2 weather years, those of the baseline." in _flat(text)
    assert "judged on different years" in _flat(text)
    # The what-if table's change is like for like too: not the 98.0 the plan expects on its own year.
    assert "| `weather_year_count=1` | 100.3 | +0.3 |" in text


def _trended_run(trend_f_per_year=0.05):
    return _tables(
        art_plan_strategies=_strategies(optimised=(97.0, 99.5), reference=(100.8, 0.89)),
        art_demand_scenarios=_scenarios(shift=-2.0).assign(trend_f_per_year=trend_f_per_year),
    )


def _render_trended(trend_f_per_year=0.05):
    backtest = pd.concat([_backtest(count=2), _backtest(count=2, scenario=101.0, trended=True)])
    what_ifs = [("trend_weather_years=True", _trended_run(trend_f_per_year))]
    return _render(_tables(eval_scenario_backtest=backtest), what_ifs)


def test_a_trended_run_joins_the_weather_window_tables():
    text = _render_trended()

    assert "| 2, trended | 100.8 | 89.0% |" in text
    assert "| 2, trended | 99.5 | 91.0% | +1.0% |" in text
    assert "which favours the baseline over a trended plan." in _flat(text)
    assert "takes the scenario mean against actual months from +5.0% to +1.0% with 2 years." in _flat(text)


@pytest.mark.parametrize(("trend", "wording"), [(0.05, "rises 0.50 F a decade"), (-0.02, "falls 0.20 F a decade")])
def test_the_scenario_bias_sentences_add_the_trended_rebuilds_and_the_trend_per_decade(trend, wording):
    text = _flat(_render_trended(trend))

    assert "trend fitted to the weather years before that plan year, the mean ran 1.0% above" in text
    assert wording in text
    assert "Both sets of figures rest on the same 1 rebuilt plan years." in text
    assert "The trend was tried because of the bias as recorded, on those years, so they do not test it" in text


def test_the_plans_for_past_years_are_compared_on_what_they_cost_in_those_years():
    text = _flat(_render_trended())

    assert "#### Plans costed on the years that happened" in text
    assert "| Optimised plan, weather years as recorded | 1,100.0 | 100.0% | 0 of 2 |" in text
    assert "| Optimised plan, weather years trended | 1,104.0 | 99.0% | 1 of 2: 2024 |" in text
    assert "| Rule of thumb | 1,100.0 | 100.0% | 1 of 2: 2025 |" in text
    assert "trended plan's realised cost was $4.0M (0.4%) more than the as-recorded plan's" in text
    assert "cheaper in 1 of the 2 years and dearer in 1" in text
    assert "ran from -$2.0M to +$10.0M" in text
    assert "in the plan year starting September 2025; without that year the average difference is -$2.0M." in text
    assert "as few as 29 weather years to replay, not 30" in text
    assert "realised cost was the same as the rule of thumb's on average" in text


def test_the_past_years_compare_the_optimised_plan_with_the_rule_of_thumb_on_cost_and_worst_year():
    backtest = pd.concat([_backtest(count=2), _backtest(count=2, scenario=101.0, trended=True)])
    baseline = _tables(eval_scenario_backtest=backtest, eval_plan_backtest=_plan_backtest(rule=(1020.0, 1220.0)))
    text = _flat(_render(baseline, [("trend_weather_years=True", _trended_run(0.05))]))

    assert (
        "The as-recorded optimised plan's realised cost was $20.0M (1.8%) less than the rule of thumb's on average, "
        "and in its worst year it served 100.0% of demand against 100.0%." in text
    )


def test_nothing_is_said_about_a_trend_when_no_run_used_one():
    text = _flat(_render(what_ifs=[("uptake_scale=0", _tables())]))

    assert "trended" not in text.split("## What-if runs")[0]
    assert "trended plan" not in text


def test_no_weather_window_section_when_no_run_changed_the_window():
    assert "### The weather window" not in _render(what_ifs=[("uptake_scale=0", _tables())])


def test_generating_runs_the_baseline_and_each_what_if_and_writes_their_numbers(tmp_path, monkeypatch):
    real_dir = tmp_path / "source-real"
    real_dir.mkdir()
    (real_dir / "gas.csv").write_text("month\n")
    seen = []

    def fake_run_pipeline(settings, graph_path, variables):
        seen.append((settings.seed, dict(variables)))
        run_id = f"run-{len(seen)}"
        cost = 100.0 + len(seen)  # each run costs a different amount
        tables = _tables(art_plan_strategies=_strategies(optimised=(cost, cost)))
        with Warehouse(settings.warehouse_path) as warehouse:
            for name, frame in tables.items():
                stamped = frame.assign(run_id=run_id) if name.startswith("art_") else frame
                if name.startswith("art_"):
                    warehouse.append(name, stamped)
                else:
                    warehouse.replace(name, stamped)
        return SimpleNamespace(
            run=SimpleNamespace(run_id=run_id), result=SimpleNamespace(status="ok", error=None)
        )

    monkeypatch.setattr(results_run, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(results_run, "_scenario_backtest", lambda *args: _backtest())
    monkeypatch.setattr(results_run, "value_models", lambda *args: _model_value())
    monkeypatch.setattr(results_run, "plan_inputs_of", lambda *args: None)
    monkeypatch.setattr(results_run, "sensitivity_table", lambda *args, **kwargs: _sensitivity())
    monkeypatch.setattr(results_run, "_weather_resamples", lambda *args: _weather_resamples())
    monkeypatch.setattr(results_run, "_plan_backtest", lambda *args: _plan_backtest())
    out = tmp_path / "RESULTS.md"

    results.write_results(out, tmp_path / "data", real_dir)

    assert seen == [
        (7, {}), (7, {"storm_surge_m": "3"}), (7, {"uptake_scale": "0"}), (7, {"temperature_shift_f": "-3"}),
        (7, {"weather_year_count": "15"}), (7, {"trend_weather_years": "True"}),
    ]
    assert (tmp_path / "data" / "real" / "gas.csv").exists()
    text = out.read_text(encoding="utf-8")
    assert "| None (baseline) | 101.0 | |" in text
    # The break-even moves are the ones the baseline run stored.
    assert "| Pipeline capacity | synthetic | +0.3% | +0.4% | 101.2 |" in text
    assert "| `temperature_shift_f=-3` | 104.0 | +3.0 |" in text


def test_a_failed_run_writes_no_file(tmp_path, monkeypatch):
    real_dir = tmp_path / "source-real"
    real_dir.mkdir()
    failed = SimpleNamespace(run=SimpleNamespace(run_id="r"), result=SimpleNamespace(status="failed", error="gate"))
    monkeypatch.setattr(results_run, "run_pipeline", lambda *args: failed)

    with pytest.raises(results.ResultsError, match="gate"):
        results.write_results(tmp_path / "RESULTS.md", tmp_path / "data", real_dir)

    assert not (tmp_path / "RESULTS.md").exists()


def test_the_flood_section_names_the_site_most_worth_protecting_and_judges_it_against_the_target():
    text = _flat(_render())

    assert "The site most worth protecting is LNG-A: up to $0.80M a year" in text
    assert "with it protected the worst case meets the 98% target" in text
    assert "| LNG-A | peaking | 0.80 | 98.5% | yes |" in text
    assert "| every site | | 1.00 | 99.0% | yes |" in text


def test_the_flood_section_states_what_meeting_r2_costs_with_and_without_protection():
    text = _flat(_render())

    assert "#### What meeting R2 costs" in text
    assert "what it takes off the cost of the unprotected row" in text
    assert "| none | yes | 101.20 | +1.20 | | 98.0% | 30,000 | 2027-01 | |" in text
    assert "| LNG-A | yes | 100.20 | +0.20 | 1.00 | 98.5% | 29,000 | 2027-01 | |" in text


def test_an_unprotected_plan_that_cannot_meet_r2_is_shown_without_a_cost():
    text = _flat(_render(_tables(art_service_target=_service_target(unprotected_met=False))))

    assert "| none | no, today's contracted capacity rules it out | | | | | | | |" in text
    assert "protection's worth under it has no dollar figure" in text


def test_a_study_the_solver_could_not_decide_is_not_worded_as_a_miss():
    undecided = _service_target(unprotected_met=False).assign(
        status=lambda frame: frame["status"].where(frame["asset_id"] != "no site", "solver could not tell")
    )

    text = _flat(_render(_tables(art_service_target=undecided)))

    assert "| none | not known, the solver ran out of time | | | | | | | |" in text
    assert "the solver could not tell whether a plan meets R2" in text
    assert "no plan within today's contracts meets R2" not in text


def test_a_protection_that_leaves_the_worst_case_short_of_the_target_says_so():
    text = _flat(_render(_tables(art_site_protection=_site_protection(lowest=0.97))))

    assert "with it protected the worst case misses the 98% target" in text


def test_a_protected_worst_case_just_short_of_the_target_never_prints_as_the_target():
    text = _flat(_render(_tables(art_site_protection=_site_protection(lowest=0.97996))))

    assert "| LNG-A | peaking | 0.80 | 97.996% | no |" in text


def test_a_run_with_no_flooded_site_has_none_to_protect():
    every_site_only = _site_protection().iloc[1:]

    assert "there is none to protect" in _render(_tables(art_site_protection=every_site_only))


def test_no_served_fraction_just_short_of_the_target_prints_as_the_target():
    short = 0.97996
    strategies = _strategies(reference=(100.0, short))
    strategies["served_fraction"] = short
    surges = _surge_outcomes_with_ceiling(short).assign(served_fraction=short, capacity_bound_served_fraction=short)
    baseline = _tables(
        eval_scenario_backtest=pd.concat([_backtest(count=2), _backtest(count=1)]),
        art_plan_strategies=strategies,
        art_plan_strategy_outcomes=_strategy_outcomes(strategies).assign(served_fraction=short),
        art_plan_surge_outcomes=surges,
    )

    text = _flat(_render(baseline, [("weather_year_count=1", _window_run((2014, 2014)))]))

    assert "98.00%" not in text
    assert "| Optimised plan | 100.0 | 110.0 | 97.996% | 97.996% |" in text
    assert "| No surge | 90% | none | 97.996% |" in text
    assert "averages for the optimised plan is 97.996%." in text
    assert "The lowest single case serves 97.996% of demand" in text
    assert "No commitment could serve more than 97.996% in the worst case" in text
    assert "| 2 (baseline) | 100.0 | 97.996% |" in text
    assert "| 2 (baseline) | 110.0 | 97.996% |" in text


def test_the_own_years_table_says_which_years_each_column_is_judged_on():
    backtest = pd.concat([_backtest(count=2), _backtest(count=1)])
    what_ifs = [("weather_year_count=1", _window_run((2014, 2014)))]

    text = _flat(_render(_tables(eval_scenario_backtest=backtest), what_ifs))

    assert "| Expected cost ($M), held-out years | Lowest single case served, fitted years |" in text
    assert "the two columns are not on one basis" in text


def test_flood_risk_wording_does_not_claim_a_lower_bound():
    text = _flat(_render())

    assert "lower bound" not in text
    assert "so on those counts the premium understates what flood risk costs" in text
    assert "so on those counts the saving understates what protection is worth" in text
    assert "could bias it either way" in text


def test_a_certain_storm_is_not_described_with_assumed_probabilities():
    surges = _surge_outcomes().query("surge_m > 0").assign(probability=1.0)

    text = _flat(_render(_tables(art_plan_surge_outcomes=surges)))

    assert "The storm is certain in this run." in text
    assert "surge probabilities above" not in text


def test_the_sensitivity_table_lists_the_largest_cost_swing_first_with_its_data_source():
    text = _render(_tables(eval_sensitivity=_sensitivity(overhauls=("CS-C-4",))))

    price = "| Citygate price level | real | 92.0 | 108.0 | 98.0% | 97.96% | none |"
    peaking = (
        "| Peaking capacity | synthetic | 101.0 | 99.5 | 97.0% | 98.5% | "
        "+10%: peaking added in January 2027, CS-C-4 overhaul, nominations in 2 months |"
    )
    assert text.index(price) < text.index(peaking)
    assert "Cost moves most with citygate price level (real, -$8.0M at -10% and +$8.0M at +10%)" in text


def test_an_input_that_raises_cost_both_ways_is_named_and_take_or_pay_explains_pipeline_capacity():
    unmoved = ((), (), (), 0, 0.0)
    pipeline = pd.DataFrame(
        [
            ("Pipeline capacity", "synthetic", -0.1, 101.5, 0.97, *unmoved),
            ("Pipeline capacity", "synthetic", 0.1, 101.0, 0.99, *unmoved),
        ],
        columns=_sensitivity().columns,
    )
    text = _flat(_render(_tables(eval_sensitivity=pd.concat([_sensitivity(), pipeline], ignore_index=True))))

    assert "Pipeline capacity raises cost whichever way it moves." in text
    assert "take-or-pay bill, which is owed on the contracted capacity" in text


def test_no_both_ways_sentence_when_every_input_lowers_cost_at_one_end():
    text = _flat(_render(_tables(eval_sensitivity=_sensitivity())))

    assert "whichever way" not in text


def test_the_what_if_intro_says_a_temperature_shift_is_costed_on_its_shifted_years():
    assert "A temperature shift is the exception: it is costed on the shifted years" in _flat(_render())


def test_the_sensitivity_section_names_the_moves_that_reach_the_service_target():
    text = _flat(_render(_tables(eval_sensitivity=_sensitivity(price_down=0.98))))

    assert (
        "The unmoved plan misses the 98% worst-case target (R2). Each of these moves alone makes it meet the target: "
        "-10% citygate price level and +10% peaking capacity." in text
    )


def test_the_break_even_section_leads_with_the_smallest_move_and_says_the_capacities_are_assumed():
    section = break_even_section(_break_even(), baseline_cost_musd=100.0)

    heading, paragraph, markdown = section.split("\n\n")
    assert heading == "### How far today's assumptions are from R2"
    assert "is 0.4% more pipeline capacity. That plan costs $101.2M, $1.2M above the $100.0M" in paragraph
    assert "assumptions, not data" in paragraph
    assert "without knowing the year" in paragraph
    lines = markdown.splitlines()
    assert lines[2] == "| Pipeline capacity | synthetic | +0.3% | +0.4% | 101.2 | +$1.2M | found |"
    assert lines[3].startswith("| Peaking capacity |")
    assert lines[4] == "| Storage capacity | synthetic | | | | | beyond 50% |"


def test_the_break_even_section_says_so_when_no_move_gave_a_plan():
    table = _break_even().iloc[[2]].assign(input="Demand level", source="real", direction="down")

    assert "No single move searched, up to 50%, gave a plan" in break_even_section(table, baseline_cost_musd=100.0)


def test_the_break_even_section_says_no_move_was_searched_for_a_plan_that_meets_the_target():
    section = break_even_section(_break_even().head(0), baseline_cost_musd=100.0)

    assert section.startswith("### How far today's assumptions are from R2")
    assert "meets R2 on today's inputs, so no move was searched" in section


def test_a_run_that_stored_no_break_even_table_reads_as_an_empty_one():
    with Warehouse() as warehouse:
        found = results_run._run_rows(warehouse, "art_break_even", "run-1")

    assert found.empty
    assert list(found.columns) == list(BREAK_EVEN_COLUMNS)


def test_the_page_puts_the_break_even_margins_under_what_moves_the_plan():
    text = _render(_tables())

    assert text.index("## What moves the plan") < text.index("### How far today's assumptions are from R2")
    assert text.index("### How far today's assumptions are from R2") < text.index("## Maintenance schedule")


def test_the_weather_figures_carry_their_spread_over_resampled_years():
    text = _flat(_render(_tables()))

    assert "Drawing that many years from it again with replacement, 4 times" in text
    assert "It does not cover a changing climate or errors in the model." in text


def test_the_uptake_check_reports_the_recorded_study_over_many_worlds():
    text = _flat(_render(_tables()))

    assert "the comparison was repeated on 100 simulated worlds" in text
