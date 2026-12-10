import pandas as pd

from citygate.agent.llm import OFFLINE_MODE
from citygate.ask import IndexedFilings, build_agent, latest_filings
from citygate.core.contracts import DocIndex


def _index() -> DocIndex:
    return DocIndex(chunks=pd.DataFrame({
        "doc_id": ["gas-supply-plan", "rate-case"],
        "chunk_id": ["c1", "c2"],
        "section": ["Item 5. Storm resilience", "Item 2. Revenue"],
        "first_page": [6, 2],
        "last_page": [6, 2],
        "text": ["The estuary LNG plant sits on low ground near the coast.", "Revenue requirement by class."],
    }))


def test_filing_search_returns_the_page_each_hit_came_from():
    (best, *_) = IndexedFilings(_index()).search("estuary LNG low ground", k=2)
    assert (best.doc_id, best.page) == ("gas-supply-plan", 6)


def test_without_a_run_there_are_no_filings_to_search(real_gold):
    assert latest_filings(real_gold) is None


def test_the_offline_agent_answers_a_benchmark_question_over_real_data(real_gold):
    answer = build_agent(real_gold).ask("What was the coldest day in 2024?")
    assert answer.mode == OFFLINE_MODE
    assert answer.rows and not answer.error
