"""Live questions come from the newest run's artifact tables, and are left out when the data cannot support one."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd
import pytest

from citygate.academy.curriculum import ChoiceExercise, LiveExercise
from citygate.academy.live import GENERATORS, latest_run_rows, resolve_live
from citygate.core.warehouse import Warehouse
from tests.academy.fakes import choice

MONTHS = [date(2027, m, 1) for m in range(1, 13)]
OLD, NEW = "run-old", "run-new"


def right_answer(question: ChoiceExercise) -> str:
    return question.options[question.answer]


def add_run(
    warehouse: Warehouse, run_id: str, started: datetime, *, peak: int, strategy: str, derates: dict, offer: str,
    model: str,
) -> None:
    """Write one run's artifact rows, stamped with the run id the way RunContext.save does."""
    warehouse.execute("INSERT INTO runs VALUES (?, 'test', '{}', ?, NULL, 'ok')", [run_id, started])
    nominations = [1000.0 + 10 * i for i in range(12)]
    nominations[peak] = 5000.0
    tables = {
        "art_supply_plan": pd.DataFrame({
            "month": MONTHS, "nomination_mmcf": nominations,
            "expected_storage_withdrawn_mmcf": [value / 2 for value in nominations],
        }),
        "art_plan_strategies": pd.DataFrame({
            "strategy": ["optimised", "rule of thumb", "storage heavy"],
            "expected_cost_musd": [100.0, 130.0, 120.0] if strategy == "optimised" else [130.0, 100.0, 120.0],
        }),
        "art_capacity_derates": pd.DataFrame(
            [{"asset_id": a, "resource": "pipeline", "month": MONTHS[0], "lost_fraction": f, "reason": why}
             for a, (f, why) in derates.items()]
        ),
        "art_maintenance_schedule": pd.DataFrame({
            "asset_id": ["CS-N-1", "CS-N-2"],
            "earliest_month": [MONTHS[0], MONTHS[0]],
            "latest_month": [MONTHS[peak], MONTHS[peak]],
            "rule_month": [MONTHS[peak], MONTHS[peak]],
            "chosen_month": [MONTHS[0], MONTHS[peak]],
            "share": [0.1, 0.1],
        }),
        "art_recommendations": pd.DataFrame({
            "customer_id": ["C1", "C2", "C3", "C4"], "offer_id": [offer, offer, "O9", "O8"], "rank": [1, 1, 1, 2],
        }),
        "art_forecast_backtest": pd.DataFrame({
            "model": ["naive", "naive", "gbm", "gbm"], "horizon_days": [1, 7, 1, 7],
            "mase": [1.0, 1.0, *([0.7, 0.9] if model == "gbm" else [1.2, 1.4])],
        }),
    }
    tables["art_capacity_surge_states"] = pd.DataFrame({
        "surge_m": [0.0, 1.0, 2.0, 3.0],
        "probability": [0.86, 0.10, 0.03, 0.01],
        "month": [MONTHS[4]] * 4,
        "pipeline_lost": 0.0,
        "peaking_lost": [0.0, 0.0, 0.6, 0.6],  # the 1 m surge takes nothing
        "storage_lost": 0.0,
    })
    tables["art_forecast_points"] = pd.DataFrame({"model": [model, model], "horizon": [1, 2]})
    tables["art_forecast_backtest"] = tables["art_forecast_backtest"].assign(
        month_ahead_mape=0.08, month_ahead_bias=0.02 if model == "gbm" else -0.03
    )
    # The newest run's worst case (97%) sits at the lowest ceiling; the older one's is below it.
    tables["art_plan_surge_outcomes"] = pd.DataFrame({
        "served_fraction": [1.0, 0.97],
        "capacity_bound_served_fraction": [1.0, 0.97 if model == "gbm" else 0.99],
        "capacity_bound_unserved_mmcf": [0.0, 300.0 if model == "gbm" else 100.0],
        "capacity_bound_limits": ["", "pipeline, peaking"],
    })
    saving = 0.4012 if model == "gbm" else 0.20
    tables["art_site_protection"] = pd.DataFrame({
        "asset_id": ["LNG-A", "every site"], "value_musd": [saving, saving + 1],
    })
    tables["art_weather_information"] = pd.DataFrame({
        "plan": ["optimised", "mean_weather", "perfect_weather_foresight"],
        "expected_cost_musd": [1582.91, 1606.34 if model == "gbm" else 1590.0, 1572.58],
    })
    for name, frame in tables.items():
        warehouse.append(name, frame.assign(run_id=run_id))


@pytest.fixture
def world() -> Warehouse:
    with Warehouse() as warehouse:
        warehouse.execute(
            "CREATE TABLE runs (run_id VARCHAR, graph VARCHAR, variables_json VARCHAR,"
            " started_at TIMESTAMPTZ, finished_at TIMESTAMPTZ, status VARCHAR)"
        )
        add_run(warehouse, OLD, datetime(2026, 1, 1, tzinfo=UTC), peak=2, strategy="rule", model="naive", offer="O1",
                derates={"CS-1": (0.50, "overhaul"), "LNG-A": (0.10, "flood")})
        add_run(warehouse, NEW, datetime(2026, 2, 1, tzinfo=UTC), peak=5, strategy="optimised", model="gbm", offer="O3",
                derates={"CS-N-1": (0.25, "anomaly_alert"), "LNG-A": (0.60, "flood"), "STOR-1": (0.0, "none")})
        yield warehouse


def test_each_generator_answers_from_the_latest_run(world):
    expected = {
        "peak_nomination_month": "June 2027",
        "peak_storage_draw_month": "June 2027",
        "cheapest_strategy": "optimised",
        "most_derated_asset": "LNG-A",
        "derate_reason": "flood",
        "backtest_winner": "gbm",
        "top_ranked_offer": "O3",
        "moved_overhaul": "January 2027",
        "surge_capacity_loss_chance": "4.0%",
        "worst_case_cause": "A capacity limit: even ignoring cost, no commitment could raise the worst case",
        "champion_month_ahead_bias": "It forecasts months too high",
        "protection_lower_bound": "Unserved gas costs the filed penalty only, and repair costs and safety are left out",
        "average_winter_cost": "$23.4M",
    }
    assert set(expected) == set(GENERATORS)
    for name, answer in expected.items():
        question = GENERATORS[name](world)
        assert right_answer(question) == answer, name
        assert len(set(question.options)) == len(question.options) >= 2
        assert question.explain


def test_the_older_runs_answers_are_never_used(world):
    old_only = {"CS-1", "overhaul", "rule of thumb", "O1", "March 2027"}
    for name, generator in GENERATORS.items():
        if name in ("moved_overhaul", "surge_capacity_loss_chance"):
            continue  # both runs share one window of months and one set of surge states
        if name in ("worst_case_cause", "champion_month_ahead_bias"):
            continue  # each offers both directions as options, so only the right answer tells the runs apart
        question = generator(world)
        assert right_answer(question) not in old_only
        assert not old_only & set(question.options) - {"rule of thumb"}


def test_changing_the_plan_changes_the_answer(world):
    before = right_answer(GENERATORS["peak_nomination_month"](world))
    world.execute("UPDATE art_supply_plan SET nomination_mmcf = 9000 WHERE run_id = ? AND month = ?", [NEW, MONTHS[8]])
    after = right_answer(GENERATORS["peak_nomination_month"](world))
    assert (before, after) == ("June 2027", "September 2027")


def test_the_storage_draw_question_sets_the_draw_beside_that_months_nomination(world):
    question = GENERATORS["peak_storage_draw_month"](world)
    assert "draw 2,500 MMcf from storage, against a nomination of 5,000 MMcf" in question.explain


def test_a_storage_draw_that_is_tied_zero_or_not_stored_makes_no_question(world):
    world.execute("UPDATE art_supply_plan SET expected_storage_withdrawn_mmcf = 2500.2 WHERE month = ?", [MONTHS[7]])
    assert GENERATORS["peak_storage_draw_month"](world) is None
    world.execute("UPDATE art_supply_plan SET expected_storage_withdrawn_mmcf = 0")
    assert GENERATORS["peak_storage_draw_month"](world) is None
    world.execute("ALTER TABLE art_supply_plan DROP COLUMN expected_storage_withdrawn_mmcf")
    assert GENERATORS["peak_storage_draw_month"](world) is None


def test_a_run_started_later_takes_over(world):
    add_run(world, "run-newest", datetime(2026, 3, 1, tzinfo=UTC), peak=0, strategy="rule", model="naive", offer="O7",
            derates={"CS-9": (0.9, "crack"), "CS-8": (0.1, "none")})
    assert right_answer(GENERATORS["peak_nomination_month"](world)) == "January 2027"
    assert right_answer(GENERATORS["most_derated_asset"](world)) == "CS-9"
    assert right_answer(GENERATORS["backtest_winner"](world)) == "naive"


def test_no_tables_means_no_question(real_gold):
    for name, generator in GENERATORS.items():
        assert generator(real_gold) is None, name


def test_a_runs_table_without_the_artifact_table_means_no_question(world):
    world.execute("DROP TABLE art_supply_plan")
    assert GENERATORS["peak_nomination_month"](world) is None
    assert GENERATORS["cheapest_strategy"](world) is not None


def test_an_empty_artifact_table_means_no_question(world):
    world.execute("DELETE FROM art_recommendations")
    assert latest_run_rows(world, "art_recommendations") is None
    assert GENERATORS["top_ranked_offer"](world) is None


def test_the_strategy_question_compares_out_of_sample_costs_when_the_run_has_them(world):
    # In sample the optimised plan wins by construction; out of sample the rule of thumb wins here.
    world.execute("DELETE FROM art_plan_strategies")
    world.execute(
        "INSERT INTO art_plan_strategies BY NAME SELECT * FROM (VALUES"
        " ('run-new', 'optimised', 100.0), ('run-new', 'rule_of_thumb', 110.0),"
        " ('run-new', 'optimised_out_of_sample', 112.0), ('run-new', 'rule_of_thumb_out_of_sample', 111.0))"
        " AS t(run_id, strategy, expected_cost_musd)"
    )

    question = GENERATORS["cheapest_strategy"](world)

    assert right_answer(question) == "rule_of_thumb"
    assert sorted(question.options) == ["optimised", "rule_of_thumb"]
    assert "not fitted to" in question.prompt


def test_the_moved_overhaul_question_offers_the_usual_month_as_a_wrong_answer(world):
    question = GENERATORS["moved_overhaul"](world)
    assert right_answer(question) == "January 2027"
    assert "June 2027" in question.options
    assert "CS-N-1" in question.prompt


def test_the_overhaul_moved_furthest_is_asked_about(world):
    world.execute(
        "UPDATE art_maintenance_schedule SET chosen_month = ? WHERE run_id = ? AND asset_id = 'CS-N-2'",
        [MONTHS[4], NEW],
    )
    assert "CS-N-1" in GENERATORS["moved_overhaul"](world).prompt


def test_no_overhaul_moved_means_no_question(world):
    world.execute("UPDATE art_maintenance_schedule SET chosen_month = rule_month")
    assert GENERATORS["moved_overhaul"](world) is None


def test_strategies_that_cost_the_same_as_shown_make_no_question(world):
    world.execute(
        "UPDATE art_plan_strategies SET expected_cost_musd = 100.000001 WHERE run_id = ? AND strategy = ?",
        [NEW, "storage heavy"],
    )
    assert GENERATORS["cheapest_strategy"](world) is None


def test_a_tie_for_first_means_no_question(world):
    world.execute("UPDATE art_supply_plan SET nomination_mmcf = 5000 WHERE run_id = ? AND month = ?", [NEW, MONTHS[7]])
    assert GENERATORS["peak_nomination_month"](world) is None


def test_a_single_asset_or_reason_cannot_make_a_question(world):
    world.execute("DELETE FROM art_capacity_derates WHERE run_id = ? AND asset_id <> 'LNG-A'", [NEW])
    assert GENERATORS["most_derated_asset"](world) is None
    assert GENERATORS["derate_reason"](world) is None


def add_derate(world, asset: str, month: int, fraction: float, reason: str) -> None:
    world.execute(
        "INSERT INTO art_capacity_derates (asset_id, resource, month, lost_fraction, reason, run_id) "
        "VALUES (?, 'pipeline', ?, ?, ?, ?)",
        [asset, MONTHS[month], fraction, reason, NEW],
    )


def test_an_assets_loss_adds_up_over_its_months_and_reasons(world):
    # CS-N-1 already has 0.25 (anomaly_alert); add 0.30 and 0.20 for a total of 0.75, above LNG-A's 0.60.
    add_derate(world, "CS-N-1", 1, 0.30, "overhaul")
    add_derate(world, "CS-N-1", 2, 0.20, "overhaul")
    asset = GENERATORS["most_derated_asset"](world)
    assert right_answer(asset) == "CS-N-1"
    assert "0.75 months" in asset.explain
    assert "overhaul" in asset.explain
    reason = GENERATORS["derate_reason"](world)
    assert right_answer(reason) == "overhaul"  # 0.50 months against 0.25 for the alert


def test_two_reasons_tied_for_the_biggest_share_make_no_reason_question(world):
    add_derate(world, "CS-N-1", 1, 0.25, "overhaul")  # ties the alert's 0.25; the asset still totals 0.50
    add_derate(world, "CS-N-1", 2, 0.20, "flood")  # now 0.70, above LNG-A
    assert right_answer(GENERATORS["most_derated_asset"](world)) == "CS-N-1"
    assert GENERATORS["derate_reason"](world) is None


def test_a_missing_value_is_not_the_biggest_loss(world):
    world.execute("UPDATE art_capacity_derates SET lost_fraction = NULL WHERE run_id = ? AND asset_id = 'LNG-A'", [NEW])
    assert right_answer(GENERATORS["most_derated_asset"](world)) == "CS-N-1"


def test_a_malformed_artifact_table_costs_one_question_not_the_lesson(world):
    world.execute("INSERT INTO art_supply_plan SELECT * FROM art_supply_plan WHERE run_id = ? AND month = ?",
                  [NEW, MONTHS[11]])  # a month repeated among the top four, which no real plan has
    world.execute("ALTER TABLE art_plan_strategies DROP COLUMN expected_cost_musd")
    entries = [
        LiveExercise(type="live", id=f"q{n}", prompt="p", explain="e", concepts=("x",), generator=name)
        for n, name in enumerate(("peak_nomination_month", "cheapest_strategy", "backtest_winner"), start=1)
    ]
    resolved = resolve_live([choice("fixed"), *entries], world)
    assert [e.id for e in resolved] == ["fixed", "q3"]  # only the backtest question survived
    assert right_answer(resolved[1]) == "gbm"


def test_an_offer_never_ranked_first_can_still_be_a_wrong_option(world):
    world.execute("UPDATE art_recommendations SET offer_id = 'O3', rank = 1 WHERE run_id = ?", [NEW])
    world.execute(
        "UPDATE art_recommendations SET rank = 2, offer_id = 'O4' WHERE run_id = ? AND customer_id = 'C4'", [NEW]
    )
    question = GENERATORS["top_ranked_offer"](world)
    assert right_answer(question) == "O3"
    assert "O4" in question.options


def test_the_same_data_gives_the_same_question(world):
    assert GENERATORS["cheapest_strategy"](world) == GENERATORS["cheapest_strategy"](world)


def test_resolve_live_keeps_the_entry_identity_and_drops_what_cannot_be_built(world):
    live = LiveExercise(type="live", id="supply-q6", prompt="p", explain="e", concepts=("expected-cost",),
                        generator="cheapest_strategy")
    gone = LiveExercise(type="live", id="supply-q7", prompt="p", explain="e", concepts=("x",),
                        generator="peak_nomination_month")
    world.execute("DROP TABLE art_supply_plan")
    resolved = resolve_live([choice("fixed"), live, gone], world)
    assert [e.id for e in resolved] == ["fixed", "supply-q6"]
    assert resolved[1].concepts == ("expected-cost",)
    assert right_answer(resolved[1]) == "optimised"


def test_the_surge_question_tells_losing_capacity_from_having_a_surge(world):
    question = GENERATORS["surge_capacity_loss_chance"](world)
    assert right_answer(question) == "4.0%"
    assert "14.0%" in question.options  # the chance of any surge at all


@pytest.mark.parametrize("lost", [0.0, 0.6])
def test_a_loss_that_is_impossible_or_certain_makes_no_surge_question(world, lost):
    world.execute("UPDATE art_capacity_surge_states SET peaking_lost = ?", [lost])
    assert GENERATORS["surge_capacity_loss_chance"](world) is None


def test_a_worst_case_below_the_ceiling_is_a_planning_choice(world):
    world.execute("UPDATE art_plan_surge_outcomes SET capacity_bound_served_fraction = 0.99 WHERE run_id = ?", [NEW])
    assert right_answer(GENERATORS["worst_case_cause"](world)).startswith("A planning choice")


def test_a_worst_case_served_in_full_makes_no_cause_question(world):
    world.execute("UPDATE art_plan_surge_outcomes SET served_fraction = 1.0 WHERE run_id = ?", [NEW])
    assert GENERATORS["worst_case_cause"](world) is None


@pytest.mark.parametrize(
    ("generator", "table", "column"),
    [
        ("worst_case_cause", "art_plan_surge_outcomes", "capacity_bound_served_fraction"),
        ("champion_month_ahead_bias", "art_forecast_backtest", "month_ahead_bias"),
    ],
)
def test_a_run_from_before_a_score_existed_makes_no_question(world, generator, table, column):
    # The warehouse leaves nulls in rows written before a column was added.
    world.execute(f"UPDATE {table} SET {column} = NULL WHERE run_id = ?", [NEW])
    assert GENERATORS[generator](world) is None
    world.execute(f"ALTER TABLE {table} DROP COLUMN {column}")
    assert GENERATORS[generator](world) is None


def test_the_bias_question_follows_the_champion_and_needs_a_visible_lean(world):
    world.execute("UPDATE art_forecast_backtest SET month_ahead_bias = -0.02 WHERE model = 'gbm'")
    assert right_answer(GENERATORS["champion_month_ahead_bias"](world)) == "It forecasts months too low"
    world.execute("UPDATE art_forecast_backtest SET month_ahead_bias = 0.0001")
    assert GENERATORS["champion_month_ahead_bias"](world) is None


def test_the_protection_question_quotes_the_latest_runs_saving(world):
    question = GENERATORS["protection_lower_bound"](world)
    assert "protecting LNG-A from flood saves $0.40M" in question.prompt
    assert right_answer(question).startswith("Unserved gas costs the filed penalty only")


def test_the_protection_question_under_a_certain_storm_mentions_no_probabilities(world):
    world.execute("DELETE FROM art_capacity_surge_states WHERE surge_m < 3")
    world.execute("UPDATE art_capacity_surge_states SET probability = 1.0")

    question = GENERATORS["protection_lower_bound"](world)

    assert "The storm is certain in this run." in question.explain
    assert "probabilities" not in question.explain
    assert right_answer(question).startswith("Unserved gas costs the filed penalty only")


def test_protection_that_saves_nothing_or_was_never_valued_makes_no_question(world):
    world.execute("UPDATE art_site_protection SET value_musd = 0 WHERE run_id = ?", [NEW])
    assert GENERATORS["protection_lower_bound"](world) is None
    world.execute("DROP TABLE art_site_protection")
    assert GENERATORS["protection_lower_bound"](world) is None


def test_the_average_winter_question_needs_the_table_and_a_saving(world):
    question = GENERATORS["average_winter_cost"](world)
    assert set(question.options) == {"$23.4M", "$10.3M", "$33.7M"}
    world.execute("UPDATE art_weather_information SET expected_cost_musd = 1582.91 WHERE plan = 'mean_weather'")
    assert GENERATORS["average_winter_cost"](world) is None
    world.execute("DROP TABLE art_weather_information")
    assert GENERATORS["average_winter_cost"](world) is None
