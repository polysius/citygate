"""The agent as an explicit state machine.

    CLASSIFY --> SEARCH_DOCUMENTS                        (a question about filings)
             --> CHECK_OUTPUT                            (not about this utility: refused)
             --> RETRIEVE --> GENERATE --> EXECUTE --> SYNTHESISE --> CHECK_OUTPUT --> DONE
                                  ^            |
                                  +-- REPAIR <-+          (a failed query, up to ``max_repairs`` times)

Each state has one function that does that state's work and returns the next state. ``run_machine``
only loops, so the route a question took is the sequence of states in ``Run.path``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from citygate.agent import guardrails
from citygate.agent.answer import DocSearcher, Status
from citygate.agent.catalogue import ColumnDoc
from citygate.agent.domains import Domain
from citygate.agent.executor import QueryError, QueryResult, run_query
from citygate.agent.guard import UnsafeSQLError, validate_select
from citygate.agent.llm import AgentError, LLMClient, SqlRequest
from citygate.agent.retrieval import SchemaRetriever, render_schema, tokenise
from citygate.core.contracts import Citation
from citygate.core.warehouse import Warehouse

DOCUMENT_HITS = 3
SUMMARY_ROWS = 5


class State(StrEnum):
    CLASSIFY = "classify"
    RETRIEVE = "retrieve"
    GENERATE = "generate"
    EXECUTE = "execute"
    REPAIR = "repair"
    SYNTHESISE = "synthesise"
    SEARCH_DOCUMENTS = "search_documents"
    CHECK_OUTPUT = "check_output"
    DONE = "done"


class Intent(StrEnum):
    DATA = "data"
    DOCUMENTS = "documents"
    OUT_OF_SCOPE = "out_of_scope"


@dataclass(frozen=True)
class Context:
    """Everything a state needs besides the run itself."""

    warehouse: Warehouse
    llm: LLMClient
    doc_searcher: DocSearcher | None
    domain: Domain
    catalogue: list[ColumnDoc]
    retriever: SchemaRetriever
    row_cap: int
    timeout_s: float
    max_repairs: int

    @property
    def allowed_tables(self) -> set[str]:
        return {doc.table for doc in self.catalogue}


@dataclass
class Run:
    """The record of one question, filled in as it moves through the states."""

    question: str
    intent: Intent | None = None
    schema: str = ""
    sql: str = ""
    result: QueryResult | None = None
    error: str = ""
    attempts: int = 0
    repairs: int = 0
    text: str = ""
    citations: tuple[Citation, ...] = ()
    status: Status = Status.ANSWERED
    path: list[State] = field(default_factory=list)


def classify_question(question: str, domain: Domain, catalogue: list[ColumnDoc]) -> Intent:
    lowered = question.lower()
    if any(re.search(rf"\b{re.escape(term)}\b", lowered) for term in domain.document_terms):
        return Intent.DOCUMENTS
    vocabulary = {_stem(w) for w in domain.terms} | {
        _stem(w) for doc in catalogue for w in tokenise(f"{doc.table} {doc.column}")
    }
    if any(_stem(word) in vocabulary for word in tokenise(question)):
        return Intent.DATA
    return Intent.OUT_OF_SCOPE


def _stem(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def classify(run: Run, ctx: Context) -> State:
    run.intent = classify_question(run.question, ctx.domain, ctx.catalogue)
    if run.intent is Intent.DOCUMENTS:
        return State.SEARCH_DOCUMENTS
    if run.intent is Intent.OUT_OF_SCOPE:
        run.status, run.text = Status.REFUSED, ctx.domain.refuse_message
        return State.CHECK_OUTPUT
    return State.RETRIEVE


def retrieve(run: Run, ctx: Context) -> State:
    columns = ctx.retriever.retrieve(run.question)
    descriptions = {t: ctx.domain.table_notes[t] for t in {c.table for c in columns} if t in ctx.domain.table_notes}
    run.schema = render_schema(columns, ctx.catalogue, descriptions)
    return State.GENERATE


def generate(run: Run, ctx: Context) -> State:
    user = f"Schema:\n{run.schema}\n\n{ctx.domain.few_shot}\nQuestion: {run.question}"
    request = SqlRequest(question=run.question, system=ctx.domain.sql_system, user=user)
    return _take_draft(run, ctx, request, first=True)


def repair(run: Run, ctx: Context) -> State:
    run.repairs += 1
    user = (
        f"Schema:\n{run.schema}\n\nQuestion: {run.question}\n\nFailed SQL:\n{run.sql}\n\n"
        f"Error:\n{run.error}\n\nReply with a corrected single SELECT query."
    )
    request = SqlRequest(
        question=run.question, system=ctx.domain.sql_system, user=user, previous_sql=run.sql, error=run.error
    )
    return _take_draft(run, ctx, request, first=False)


def _take_draft(run: Run, ctx: Context, request: SqlRequest, *, first: bool) -> State:
    try:
        draft = ctx.llm.draft_sql(request)
    except AgentError as error:
        return _fail(run, str(error))
    if not draft.sql:
        # A client with nothing to offer is not an error; on a first draft it is an honest "I cannot answer".
        if first:
            run.status, run.text = Status.DECLINED, draft.rationale
            return State.CHECK_OUTPUT
        return _fail(run, draft.rationale)
    run.sql = draft.sql
    run.attempts += 1
    return State.EXECUTE


def execute(run: Run, ctx: Context) -> State:
    try:
        checked = validate_select(run.sql, ctx.allowed_tables)
        run.sql = checked.sql
        run.result = run_query(ctx.warehouse, run.sql, row_cap=ctx.row_cap, timeout_s=ctx.timeout_s)
    except (UnsafeSQLError, QueryError) as error:
        run.error = str(error)
        if run.repairs < ctx.max_repairs:
            return State.REPAIR
        return _fail(run, run.error)
    run.error = ""
    return State.SYNTHESISE


def _fail(run: Run, error: str) -> State:
    run.status, run.error = Status.FAILED, error
    run.text = "I could not produce a working query for that question."
    run.result = None
    return State.CHECK_OUTPUT


def synthesise(run: Run, ctx: Context) -> State:
    assert run.result is not None  # EXECUTE only routes here with a result
    run.text = describe_result(run.result, ctx.row_cap)
    return State.CHECK_OUTPUT


def describe_result(result: QueryResult, row_cap: int) -> str:
    """A plain sentence for a result set, written from the rows alone so no number can be invented."""
    if not result.rows:
        return "No matching data was found."
    shown = [
        ", ".join(f"{name} = {_format_value(value)}" for name, value in zip(result.columns, row, strict=True))
        for row in result.rows[:SUMMARY_ROWS]
    ]
    hidden = len(result.rows) - len(shown)
    text = f"{len(result.rows)} row{'s' if len(result.rows) != 1 else ''}: " + "; ".join(shown)
    if hidden:
        text += f"; and {hidden} more"
    if result.truncated:
        text += f" (the list is partial: it stops at the {row_cap}-row cap)"
    return text + "."


def _format_value(value: Any) -> str:
    return f"{value:,.2f}" if isinstance(value, float) else str(value)


def search_documents(run: Run, ctx: Context) -> State:
    if ctx.doc_searcher is None:
        run.status, run.text = Status.DECLINED, ctx.domain.no_documents_message
        return State.CHECK_OUTPUT
    hits = ctx.doc_searcher.search(run.question, DOCUMENT_HITS)
    if not hits:
        run.status, run.text = Status.DECLINED, "No matching passage was found in the filed documents."
        return State.CHECK_OUTPUT
    run.citations = tuple(Citation(doc_id=hit.doc_id, page=hit.page) for hit in hits)
    run.text = " ".join(f"{hit.text.strip()} [{hit.doc_id}, page {hit.page}]" for hit in hits)
    return State.CHECK_OUTPUT


def check_output(run: Run, ctx: Context) -> State:
    decision = guardrails.check_output(run.text)
    if not decision.allowed:
        run.status, run.text, run.result, run.sql = Status.BLOCKED, decision.reason, None, ""
    return State.DONE


TRANSITIONS: dict[State, Callable[[Run, Context], State]] = {
    State.CLASSIFY: classify,
    State.RETRIEVE: retrieve,
    State.GENERATE: generate,
    State.EXECUTE: execute,
    State.REPAIR: repair,
    State.SYNTHESISE: synthesise,
    State.SEARCH_DOCUMENTS: search_documents,
    State.CHECK_OUTPUT: check_output,
}


def run_machine(question: str, ctx: Context) -> Run:
    run = Run(question=question)
    state = State.CLASSIFY
    while state is not State.DONE:
        run.path.append(state)
        state = TRANSITIONS[state](run, ctx)
    return run
