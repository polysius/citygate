"""The state machine: routes, repairs, giving up, the filings route and the row cap."""

from __future__ import annotations

from citygate.agent import Agent, DocHit, Status
from citygate.agent.catalogue import build_catalogue
from citygate.agent.domains import CITYGATE
from citygate.agent.machine import Context, State, run_machine
from citygate.agent.retrieval import SchemaRetriever
from citygate.core.contracts import Citation
from tests.agent.fakes import FailingLLM, FakeDocSearcher, ScriptedLLM

GOOD = "SELECT count(*) AS assets FROM dim_asset"
BAD = "SELECT no_such_column FROM dim_asset"


def machine_run(warehouse, llm, question="How many assets are there?", doc_searcher=None, max_repairs=2):
    catalogue = build_catalogue(warehouse)
    context = Context(
        warehouse=warehouse, llm=llm, doc_searcher=doc_searcher, domain=CITYGATE, catalogue=catalogue,
        retriever=SchemaRetriever(catalogue), row_cap=200, timeout_s=10, max_repairs=max_repairs,
    )
    return run_machine(question, context)


def test_a_question_that_works_first_time_takes_the_straight_path(agent_warehouse):
    run = machine_run(agent_warehouse, ScriptedLLM(GOOD))
    assert run.path == [
        State.CLASSIFY, State.RETRIEVE, State.GENERATE, State.EXECUTE, State.SYNTHESISE, State.CHECK_OUTPUT,
    ]
    assert run.status is Status.ANSWERED and run.attempts == 1 and run.repairs == 0


def test_a_failing_sql_is_repaired_once_when_the_model_fixes_it_on_the_second_try(agent_warehouse):
    llm = ScriptedLLM(BAD, GOOD)
    run = machine_run(agent_warehouse, llm)

    assert run.status is Status.ANSWERED
    assert run.attempts == 2 and run.repairs == 1
    assert run.path.count(State.REPAIR) == 1
    assert run.result.rows == ((15,),)
    first, repair = llm.requests
    assert first.previous_sql == "" and first.error == ""
    assert repair.previous_sql == BAD and "no_such_column" in repair.error  # the model is told what went wrong


def test_the_agent_reports_the_repair_in_the_answer(agent_warehouse):
    answer = Agent(agent_warehouse, ScriptedLLM(BAD, GOOD)).ask("How many assets are there?")
    assert (answer.status, answer.attempts, answer.rows, answer.error) == (Status.ANSWERED, 2, ((15,),), "")


def test_the_machine_gives_up_after_two_repairs(agent_warehouse):
    llm = ScriptedLLM(BAD)
    run = machine_run(agent_warehouse, llm)

    assert run.status is Status.FAILED
    assert run.attempts == 3 and run.repairs == 2  # the first draft plus two repairs, and no more
    assert len(llm.requests) == 3
    assert "no_such_column" in run.error
    assert run.path.count(State.REPAIR) == 2 and run.path[-1] is State.CHECK_OUTPUT


def test_the_number_of_repairs_is_configurable(agent_warehouse):
    run = machine_run(agent_warehouse, ScriptedLLM(BAD), max_repairs=0)
    assert run.status is Status.FAILED and run.attempts == 1


def test_a_query_the_guard_rejects_is_repaired_like_any_other_failure(agent_warehouse):
    llm = ScriptedLLM("SELECT * FROM silver_secret", GOOD)
    run = machine_run(agent_warehouse, llm)
    assert run.status is Status.ANSWERED and "not in the allowed set" in llm.requests[1].error


def test_a_model_error_fails_the_question_with_the_message_and_no_repair(agent_warehouse):
    answer = Agent(agent_warehouse, FailingLLM()).ask("How many assets are there?")
    assert answer.status is Status.FAILED and answer.error == "The model service is down."
    assert answer.attempts == 0 and answer.rows == ()


def test_a_client_with_nothing_to_offer_is_a_decline_not_a_failure(agent_warehouse):
    answer = Agent(agent_warehouse, ScriptedLLM("")).ask("How many assets are there?")
    assert answer.status is Status.DECLINED and answer.sql == ""


def test_the_answer_says_which_mode_produced_it(agent_warehouse):
    answer = Agent(agent_warehouse, ScriptedLLM(GOOD)).ask("How many assets are there?")
    assert answer.mode == "live"


def test_a_result_longer_than_the_row_cap_is_cut_and_the_text_says_so(agent_warehouse):
    llm = ScriptedLLM("SELECT date FROM fct_weather_daily ORDER BY date")
    answer = Agent(agent_warehouse, llm, row_cap=5).ask("List the weather days")
    assert len(answer.rows) == 5 and "partial" in answer.text and "5-row cap" in answer.text


def test_the_default_row_cap_is_two_hundred(agent_warehouse):
    answer = Agent(agent_warehouse, ScriptedLLM("SELECT date FROM fct_weather_daily")).ask("List the weather days")
    assert len(answer.rows) == 200


def test_an_empty_result_says_no_data_was_found(agent_warehouse):
    sql = "SELECT asset_id FROM dim_asset WHERE kind = 'nothing'"
    assert "No matching data" in Agent(agent_warehouse, ScriptedLLM(sql)).ask("Which assets match?").text


def test_the_text_comes_from_the_rows_alone(agent_warehouse):
    answer = Agent(agent_warehouse, ScriptedLLM(GOOD)).ask("How many assets are there?")
    assert answer.text == "1 row: assets = 15."


def test_a_new_artifact_table_is_queryable_as_soon_as_a_run_writes_it(agent_warehouse):
    agent = Agent(agent_warehouse, ScriptedLLM("SELECT count(*) AS n FROM art_fresh"))
    assert agent.ask("How many fresh assets are there?").status is Status.FAILED  # the table does not exist yet
    agent_warehouse.execute("CREATE TABLE art_fresh AS SELECT 1 AS run_id UNION ALL SELECT 2")
    assert agent.ask("How many fresh assets are there?").rows == ((2,),)


# --- the filings route ---------------------------------------------------------------------------------

FILING_QUESTION = "What does the supply plan filing say about peaking capacity?"


def test_a_question_about_filings_goes_to_the_document_search(agent_warehouse):
    hits = [
        DocHit("Peaking capacity is 3,250 MMcf.", "gas-supply-plan", 12),
        DocHit("LNG is stored on site.", "rate-case", 4),
    ]
    searcher = FakeDocSearcher(hits)
    llm = ScriptedLLM(GOOD)
    answer = Agent(agent_warehouse, llm, doc_searcher=searcher).ask(FILING_QUESTION)

    assert answer.status is Status.ANSWERED
    assert searcher.queries == [(FILING_QUESTION, 3)]
    assert answer.citations == (Citation("gas-supply-plan", 12), Citation("rate-case", 4))
    assert "Peaking capacity is 3,250 MMcf. [gas-supply-plan, page 12]" in answer.text
    assert llm.requests == [] and answer.sql == "" and answer.rows == ()


def test_asking_what_a_document_says_goes_to_the_document_search(agent_warehouse):
    # "supply plan" also names the optimiser's plan, so the phrasing is what marks a filings question.
    question = "what does the supply plan say about storm resilience?"
    searcher = FakeDocSearcher([DocHit("Both LNG plants sit above the 100-year flood line.", "gas-supply-plan", 7)])
    answer = Agent(agent_warehouse, ScriptedLLM(GOOD), doc_searcher=searcher).ask(question)

    assert answer.status is Status.ANSWERED
    assert answer.citations == (Citation("gas-supply-plan", 7),)


def test_a_data_question_never_touches_the_document_search(agent_warehouse):
    searcher = FakeDocSearcher([DocHit("x", "d", 1)])
    llm = ScriptedLLM("SELECT month, nomination_mmcf FROM art_supply_plan")
    question = "Which month of the plan has the highest nomination?"
    answer = Agent(agent_warehouse, llm, doc_searcher=searcher).ask(question)
    assert answer.status is Status.ANSWERED and searcher.queries == [] and answer.citations == ()


def test_the_route_is_chosen_by_the_classifier(agent_warehouse):
    docs = machine_run(agent_warehouse, ScriptedLLM(GOOD), FILING_QUESTION, FakeDocSearcher([DocHit("t", "d", 1)]))
    data = machine_run(agent_warehouse, ScriptedLLM(GOOD), "Which month of the plan has the highest nomination?")
    assert docs.path == [State.CLASSIFY, State.SEARCH_DOCUMENTS, State.CHECK_OUTPUT]
    assert State.SEARCH_DOCUMENTS not in data.path


def test_without_a_document_search_a_filings_question_is_declined(agent_warehouse):
    answer = Agent(agent_warehouse, ScriptedLLM(GOOD)).ask(FILING_QUESTION)
    assert answer.status is Status.DECLINED and "no document search is connected" in answer.text


def test_a_search_with_no_hits_is_declined(agent_warehouse):
    answer = Agent(agent_warehouse, ScriptedLLM(GOOD), doc_searcher=FakeDocSearcher([])).ask(FILING_QUESTION)
    assert answer.status is Status.DECLINED and answer.citations == ()


def test_the_agent_defines_the_document_protocol_but_does_not_import_the_docs_module():
    import re
    from pathlib import Path

    import citygate.agent as package

    for path in Path(package.__file__).parent.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+citygate\.docs", source, re.MULTILINE), path


def test_a_question_about_overhauls_is_in_scope_before_any_run_has_scheduled_one(agent_warehouse):
    run = machine_run(agent_warehouse, ScriptedLLM(GOOD), question="When is each turbine overhaul?")
    assert run.status is not Status.REFUSED
