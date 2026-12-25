"""One way to build the question-answering agent, shared by the CLI, the console and the API server.

The agent answers data questions with SQL over the warehouse. Questions about the filings
go to the page-cited chunks that the latest successful run indexed.
"""

from __future__ import annotations

from dataclasses import dataclass

from citygate.agent.agent import Agent
from citygate.agent.answer import DocHit
from citygate.agent.benchmark import load_questions
from citygate.agent.guardrails import RateLimiter
from citygate.agent.llm import AnthropicLLM, LLMClient, OfflineLLM
from citygate.core.contracts import DocIndex
from citygate.core.warehouse import Warehouse
from citygate.docs.search import cited_search

LATEST_RUN_SQL = "SELECT run_id FROM runs WHERE status = 'ok' ORDER BY started_at DESC LIMIT 1"


@dataclass(frozen=True)
class IndexedFilings:
    """The agent's document search, over one run's indexed filings."""

    index: DocIndex

    def search(self, query: str, k: int) -> list[DocHit]:
        return [DocHit(hit.text, hit.citation.doc_id, hit.citation.page) for hit in cited_search(self.index, query, k)]


def latest_run_id(warehouse: Warehouse) -> str | None:
    if not warehouse.has_table("runs"):
        return None
    found = warehouse.query(LATEST_RUN_SQL)
    return None if found.empty else str(found["run_id"].iloc[0])


def latest_filings(warehouse: Warehouse) -> IndexedFilings | None:
    run_id = latest_run_id(warehouse)
    if run_id is None or not warehouse.has_table("art_doc_chunks"):
        return None
    chunks = warehouse.query(
        "SELECT doc_id, chunk_id, section, first_page, last_page, text FROM art_doc_chunks WHERE run_id = ?", [run_id]
    )
    return IndexedFilings(DocIndex(chunks=chunks)) if not chunks.empty else None


def build_agent(warehouse: Warehouse, *, live: bool = False, rate_limiter: RateLimiter | None = None) -> Agent:
    """An agent over ``warehouse``. Offline it answers only its benchmark questions; ``live`` asks Claude.

    A server builds one agent per request, so it passes the ``rate_limiter`` that outlives them.
    """
    llm: LLMClient = AnthropicLLM() if live else OfflineLLM(load_questions())
    return Agent(warehouse, llm, doc_searcher=latest_filings(warehouse), rate_limiter=rate_limiter)
