"""Fake model clients and a fake filings search for the agent tests."""

from __future__ import annotations

from citygate.agent.answer import DocHit
from citygate.agent.llm import AgentError, SqlDraft, SqlRequest


class ScriptedLLM:
    """Returns scripted SQL drafts in order, then repeats the last one, and records every request."""

    mode = "live"
    model = "scripted"

    def __init__(self, *sql: str):
        self._sql = sql
        self.requests: list[SqlRequest] = []

    def draft_sql(self, request: SqlRequest) -> SqlDraft:
        self.requests.append(request)
        index = min(len(self.requests) - 1, len(self._sql) - 1)
        return SqlDraft(sql=self._sql[index], rationale="scripted")


class FailingLLM:
    mode = "live"
    model = "failing"

    def draft_sql(self, request: SqlRequest) -> SqlDraft:
        raise AgentError("The model service is down.")


class FakeDocSearcher:
    def __init__(self, hits: list[DocHit]):
        self._hits = hits
        self.queries: list[tuple[str, int]] = []

    def search(self, query: str, k: int) -> list[DocHit]:
        self.queries.append((query, k))
        return self._hits[:k]
