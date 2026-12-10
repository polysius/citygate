"""What the agent returns, and the one interface it needs from the filings module."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol

from citygate.core.contracts import Citation


class Status(StrEnum):
    ANSWERED = "answered"
    DECLINED = "declined"  # the model path cannot answer (offline and no matching question, no documents connected)
    REFUSED = "refused"  # not about this utility
    BLOCKED = "blocked"  # stopped by an input or output guardrail
    RATE_LIMITED = "rate_limited"
    FAILED = "failed"  # no working query after the repairs, or the model errored


@dataclass(frozen=True)
class Answer:
    question: str
    mode: str  # "live" or "offline-benchmark": says whether a model wrote the SQL
    sql: str
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    text: str
    citations: tuple[Citation, ...]
    attempts: int  # SQL queries tried: the first draft plus each repair
    error: str
    status: Status = Status.ANSWERED


@dataclass(frozen=True)
class DocHit:
    text: str
    doc_id: str
    page: int


class DocSearcher(Protocol):
    """Search over the filed documents. Implemented by the docs module; the agent only calls it."""

    def search(self, query: str, k: int) -> list[DocHit]: ...
