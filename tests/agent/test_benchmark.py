"""The benchmark, execution accuracy, failure classes and the regression gate."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from citygate.agent import Agent, OfflineLLM, Status, load_questions
from citygate.agent.benchmark import results_match
from citygate.agent.catalogue import build_catalogue
from citygate.agent.evaluate import evaluate
from citygate.agent.executor import run_query
from citygate.agent.failures import classify_failure
from citygate.agent.guard import validate_select
from citygate.agent.regression import BASELINE_PATH, baseline_from, check
from tests.agent.fakes import ScriptedLLM
from tests.agent.world import MONTHS, add_run
from tests.timing import stopwatch

QUESTIONS = load_questions()
LATEST_RUN_FILTER = "run_id = (SELECT run_id FROM runs WHERE status = 'ok' ORDER BY started_at DESC LIMIT 1)"


def offline_agent(warehouse):
    return Agent(warehouse, OfflineLLM(QUESTIONS))


def test_the_benchmark_has_about_thirty_unique_questions():
    assert 25 <= len(QUESTIONS) <= 40
    assert len({q.id for q in QUESTIONS}) == len({q.question for q in QUESTIONS}) == len(QUESTIONS)


def test_gold_sql_passes_the_guard_it_will_run_through(agent_warehouse):
    allowed = {doc.table for doc in build_catalogue(agent_warehouse)}
    for question in QUESTIONS:
        validate_select(question.gold_sql, allowed)


def test_every_gold_query_returns_a_real_answer_not_an_empty_or_null_one(agent_warehouse):
    # Offline accuracy compares gold with gold, so a broken query that returns one NULL row would still "pass".
    for question in QUESTIONS:
        rows = run_query(agent_warehouse, question.gold_sql).rows
        assert rows, f"{question.id} returns no rows"
        assert not any(all(value is None for value in row) for row in rows), f"{question.id} returns an all-NULL row"


def test_gold_answers_are_what_the_questions_ask_for(agent_warehouse):
    def gold(question_id):
        question = next(q for q in QUESTIONS if q.id == question_id)
        return run_query(agent_warehouse, question.gold_sql).rows

    assert gold("q04") == ((15,),)  # 12 compressor units, 2 LNG plants, 1 storage field
    assert gold("q05") == ((12,),)
    assert gold("q07") == ((1604279.0,),)  # the real 2024 customer count
    assert gold("q21")[0][1] == 5000.0  # the plan's peak nomination in the latest run
    assert {row[0] for row in gold("q22")} == {"CS-N-1", "LNG-A"}
    assert gold("q23") == (("thermostat",),)
    assert gold("q29") == (("CS-C-2", MONTHS[3]), ("CS-N-1", MONTHS[1]))  # each overhaul's chosen month
    assert gold("q30") == ((0.40,),)  # the optimised row of the latest run, not the older 0.75
    assert gold("q31") == ((True,),)  # the worst case, 0.97, is at the lowest ceiling; the older run's is not
    assert gold("q32") == (("pipeline, peaking",),)  # the limits of the case with the lowest ceiling
    assert gold("q33") == (("hdd_linear",),)  # the only positive bias in the latest run
    assert gold("q34") == (("gbm",),)
    assert gold("q35") == (("LNG-A", 0.50),)  # not the every-site row; in the older run LNG-B is worth more
    assert gold("q36") == ((2.5,),)  # the latest run's mean-weather plan less its optimised one, not the older run's
    assert gold("q37") == (("ceiling_short", 97.0),)  # the unprotected row; the older run's plan meets the target
    assert gold("q38") == ((MONTHS[5], 20.0),)  # the latest run's month with unserved gas
    assert gold("q39") == ((0.3,),)  # the latest run's pipeline row, as a percent


def test_offline_execution_accuracy_is_one_over_every_benchmark_question(agent_warehouse):
    llm = OfflineLLM(QUESTIONS)
    with stopwatch() as timing:
        report = evaluate(Agent(agent_warehouse, llm), agent_warehouse, QUESTIONS, llm.mode)

    assert report["skipped"] == []
    assert report["summary"]["questions"] == len(QUESTIONS)
    assert report["summary"]["execution_accuracy"] == 1.0, [r for r in report["per_question"] if not r["correct"]]
    assert report["mode"] == "offline-benchmark"
    # All the questions took 0.8 s of CPU when this budget was set; about 3 times that.
    assert timing.cpu_seconds < 2.5


def test_offline_accuracy_over_the_real_gold_tables_alone(real_gold):
    # The real_gold fixture has no recsys or artifact tables: those questions are skipped, the rest all pass.
    llm = OfflineLLM(QUESTIONS)
    report = evaluate(Agent(real_gold, llm), real_gold, QUESTIONS, llm.mode)

    assert report["summary"]["questions"] == 16
    assert set(report["skipped"]) == {f"q{i}" for i in range(17, 40)}
    assert report["summary"]["execution_accuracy"] == 1.0


def test_every_offline_answer_says_it_is_not_a_model(agent_warehouse):
    agent = offline_agent(agent_warehouse)
    for question in QUESTIONS[:5]:
        answer = agent.ask(question.question, user_id=question.id)
        assert answer.mode == "offline-benchmark" and answer.status is Status.ANSWERED


def test_an_unknown_question_is_declined_with_no_sql(agent_warehouse):
    answer = offline_agent(agent_warehouse).ask("Which month has the cheapest weather?")
    assert answer.status is Status.DECLINED and answer.sql == "" and answer.rows == ()
    assert "Offline mode answers only the benchmark questions" in answer.text
    assert answer.mode == "offline-benchmark"


def test_the_offline_answer_to_a_benchmark_question_has_the_expected_numbers(agent_warehouse):
    answer = offline_agent(agent_warehouse).ask("What was the coldest day in 2024?")
    assert answer.columns == ("date", "tavg_f") and answer.rows[0][1] == 15.0
    assert str(answer.rows[0][0])[:10] == "2024-12-22"  # the fixture stores dates as timestamps
    assert answer.attempts == 1 and answer.error == ""


def test_a_newer_run_changes_the_answer_about_the_plan(agent_warehouse):
    # Perturbation: a run started later with a different peak nomination month must become the answer.
    agent = offline_agent(agent_warehouse)
    before = agent.ask("Which month of the plan has the highest nomination?")
    add_run(
        agent_warehouse, "run-newest", datetime(2026, 3, 1, tzinfo=UTC), peak_month=0, minimum_served=0.9,
        cheapest="optimised", alerts=[], lost={}, top_offer="O2", worst_variance_month=1,
    )
    after = agent.ask("Which month of the plan has the highest nomination?")

    assert str(before.rows[0][0]) == "2027-04-01"
    assert str(after.rows[0][0]) == "2026-11-01"
    assert agent.ask("What is the top recommended offer category?").rows == (("audit",),)


def test_the_latest_run_filter_matters_the_older_run_has_a_different_answer(agent_warehouse):
    oldest = run_query(
        agent_warehouse,
        "SELECT month FROM art_supply_plan WHERE run_id = 'run-old' ORDER BY nomination_mmcf DESC LIMIT 1",
    ).rows
    latest = run_query(
        agent_warehouse,
        f"SELECT month FROM art_supply_plan WHERE {LATEST_RUN_FILTER} ORDER BY nomination_mmcf DESC LIMIT 1",
    ).rows
    assert oldest != latest


def test_a_changed_gold_table_changes_the_gold_answer(agent_warehouse):
    agent = offline_agent(agent_warehouse)
    before = agent.ask("How many supply assets does the utility have?").rows
    agent_warehouse.execute("DELETE FROM dim_asset WHERE kind = 'lng_peaking'")
    assert before == ((15,),) and agent.ask("How many supply assets does the utility have?").rows == ((13,),)


# --- scoring --------------------------------------------------------------------------------------------


def test_results_match_ignores_row_order_unless_the_question_asks_for_an_order():
    assert results_match([(1,), (2,)], [(2,), (1,)])
    assert not results_match([(1,), (2,)], [(2,), (1,)], ordered=True)
    assert results_match([(1,), (2,)], [(1,), (2,)], ordered=True)


def test_results_match_treats_duplicates_and_float_noise_correctly():
    assert results_match([(1.001,)], [(1.0,)])
    assert not results_match([(1,), (1,)], [(1,)])
    assert not results_match([(1,)], [(2,)])


def test_a_wrong_answer_scores_zero_and_is_classified(agent_warehouse):
    wrong = ScriptedLLM("SELECT count(*) FROM dim_asset WHERE kind = 'lng_peaking'")
    report = evaluate(Agent(agent_warehouse, wrong), agent_warehouse, QUESTIONS[3:4], "live")
    (row,) = report["per_question"]
    assert row["correct"] is False and row["failure_class"] == "wrong_filter"
    assert report["summary"]["execution_accuracy"] == 0.0


@pytest.mark.parametrize(
    ("status", "error", "predicted", "expected"),
    [
        ("declined", "", "", "declined"),
        ("failed", 'Binder Error: Referenced column "x" not found in FROM clause', "SELECT x FROM dim_asset",
         "hallucinated_column"),
        ("failed", "Table nope is not in the allowed set.", "SELECT * FROM nope", "hallucinated_column"),
        ("answered", "", "SELECT count(*) FROM dim_customer", "wrong_join"),
        ("answered", "", "SELECT asset_id FROM dim_asset", "aggregation_error"),
        ("answered", "", "SELECT count(*) FROM dim_asset WHERE kind = 'x'", "wrong_filter"),
        ("answered", "", "", "other"),
    ],
)
def test_failure_classes(status, error, predicted, expected):
    assert classify_failure(status, error, predicted, "SELECT count(*) FROM dim_asset") == expected


# --- regression gate ------------------------------------------------------------------------------------


def report_with(accuracy, ids=("q01", "q02"), mode="offline-benchmark"):
    return {"mode": mode, "summary": {"execution_accuracy": accuracy}, "per_question": [{"id": i} for i in ids]}


def test_the_gate_passes_within_the_allowed_drop_and_fails_beyond_it():
    baseline = {"execution_accuracy": 1.0, "question_ids": ["q01", "q02"], "mode": "offline-benchmark"}
    assert check(report_with(0.95), baseline, 0.10)[0]
    passed, message = check(report_with(0.80), baseline, 0.10)
    assert not passed and "drop +0.200" in message


def test_the_gate_refuses_to_compare_different_questions_or_modes():
    baseline = {"execution_accuracy": 1.0, "question_ids": ["q01", "q02"], "mode": "offline-benchmark"}
    assert not check(report_with(1.0, ids=("q01",)), baseline)[0]
    assert not check(report_with(1.0, mode="live"), baseline)[0]


def test_the_stored_baseline_matches_the_benchmark_and_the_offline_run(agent_warehouse):
    stored = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    llm = OfflineLLM(QUESTIONS)
    report = evaluate(Agent(agent_warehouse, llm), agent_warehouse, QUESTIONS, llm.mode)
    assert stored == baseline_from(report)
    assert check(report, stored)[0]
