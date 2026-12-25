"""The public entry point: guardrails around the state machine."""

from __future__ import annotations

from citygate.agent import guardrails
from citygate.agent.answer import Answer, DocSearcher, Status
from citygate.agent.catalogue import ColumnDoc, build_catalogue
from citygate.agent.domains import CITYGATE, Domain
from citygate.agent.executor import DEFAULT_ROW_CAP, DEFAULT_TIMEOUT_S, disable_external_access
from citygate.agent.llm import LLMClient
from citygate.agent.machine import Context, Run, run_machine
from citygate.agent.retrieval import SchemaRetriever
from citygate.core.warehouse import Warehouse

MAX_REPAIRS = 2


class Agent:
    """Answers plain-language questions over the gold tables and the artifact tables of every run.

    Building one cuts ``warehouse`` off from the file system, so load any files into it first.
    """

    def __init__(
        self,
        warehouse: Warehouse,
        llm: LLMClient,
        doc_searcher: DocSearcher | None = None,
        *,
        row_cap: int = DEFAULT_ROW_CAP,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        max_repairs: int = MAX_REPAIRS,
        rate_limiter: guardrails.RateLimiter | None = None,
        domain: Domain = CITYGATE,
    ):
        disable_external_access(warehouse)
        self._warehouse = warehouse
        self._llm = llm
        self._doc_searcher = doc_searcher
        self._row_cap = row_cap
        self._timeout_s = timeout_s
        self._max_repairs = max_repairs
        self._rate_limiter = rate_limiter or guardrails.RateLimiter()
        self._domain = domain
        self._indexed: tuple[tuple[ColumnDoc, ...], SchemaRetriever] | None = None

    def ask(self, question: str, user_id: str = "anonymous") -> Answer:
        if not self._rate_limiter.allow(user_id):
            return self._without_query(question, Status.RATE_LIMITED, "Too many questions. Please wait a moment.")
        decision = guardrails.check_input(question)
        if not decision.allowed:
            return self._without_query(question, Status.BLOCKED, decision.reason)
        run = run_machine(question, self._context())
        return self._answer(run)

    def _context(self) -> Context:
        # The catalogue is rebuilt per question because a run may have written new artifact tables since the last one.
        catalogue = build_catalogue(self._warehouse, self._domain)
        return Context(
            warehouse=self._warehouse,
            llm=self._llm,
            doc_searcher=self._doc_searcher,
            domain=self._domain,
            catalogue=catalogue,
            retriever=self._retriever_for(catalogue),
            row_cap=self._row_cap,
            timeout_s=self._timeout_s,
            max_repairs=self._max_repairs,
        )

    def _retriever_for(self, catalogue: list[ColumnDoc]) -> SchemaRetriever:
        key = tuple(catalogue)
        if self._indexed is None or self._indexed[0] != key:
            self._indexed = (key, SchemaRetriever(catalogue))
        return self._indexed[1]

    def _answer(self, run: Run) -> Answer:
        result = run.result
        return Answer(
            question=run.question,
            mode=self._llm.mode,
            sql=run.sql,
            columns=result.columns if result else (),
            rows=result.rows if result else (),
            text=run.text,
            citations=run.citations,
            attempts=run.attempts,
            error=run.error,
            status=run.status,
        )

    def _without_query(self, question: str, status: Status, text: str) -> Answer:
        return Answer(
            question=question, mode=self._llm.mode, sql="", columns=(), rows=(), text=text,
            citations=(), attempts=0, error="", status=status,
        )
