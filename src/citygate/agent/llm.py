"""The model behind the agent: one protocol and two clients.

``AnthropicLLM`` asks Claude for JSON ``{"sql", "rationale"}`` through structured outputs.
``OfflineLLM`` has no model at all: it recognises the benchmark questions and returns their gold SQL.
Both tell the agent their ``mode`` so an answer never passes the offline path off as a model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

from citygate.agent.benchmark import BenchmarkQuestion
from citygate.agent.retrieval import BM25, tokenise

LIVE_MODE = "live"
OFFLINE_MODE = "offline-benchmark"

MODEL = "claude-opus-5-5"
BETAS = ["server-side-fallback-2026-07-01"]
MAX_TOKENS = 16000

# Normalised BM25 similarity (1.0 is the benchmark question itself) a question needs to count as a match.
OFFLINE_THRESHOLD = 0.6


class AgentError(RuntimeError):
    """The model could not be reached or refused. The message is safe to show the user."""


@dataclass(frozen=True)
class SqlRequest:
    question: str
    system: str
    user: str  # schema, examples and question already rendered for a model
    previous_sql: str = ""  # set on a repair
    error: str = ""  # why previous_sql failed


@dataclass(frozen=True)
class SqlDraft:
    sql: str  # empty when the client cannot answer
    rationale: str


class LLMClient(Protocol):
    mode: str

    def draft_sql(self, request: SqlRequest) -> SqlDraft: ...


_DRAFT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"sql": {"type": "string"}, "rationale": {"type": "string"}},
    "required": ["sql", "rationale"],
    "additionalProperties": False,
}


class AnthropicLLM:
    """Claude through the Anthropic SDK, which is an optional extra and imported only when a call is made.

    Credentials come from the environment (``ANTHROPIC_API_KEY`` or an ``ant auth login`` profile) and are
    never read here. Tests pass a fake ``client``.
    """

    mode = LIVE_MODE

    def __init__(self, client: Any = None, model: str = MODEL):
        self._client = client
        self.model = model

    def draft_sql(self, request: SqlRequest) -> SqlDraft:
        client = self._client or self._default_client()
        try:
            message = client.beta.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                betas=BETAS,
                fallbacks="default",
                output_config={"effort": "medium", "format": {"type": "json_schema", "schema": _DRAFT_SCHEMA}},
                system=request.system,
                messages=[{"role": "user", "content": request.user}],
            )
        except _anthropic_errors() as error:
            raise AgentError(_describe_api_error(error)) from error
        return _parse_draft(message)

    def _default_client(self) -> Any:
        try:
            import anthropic
        except ImportError as error:
            raise AgentError("The anthropic package is not installed. Run: uv sync --extra llm") from error
        self._client = anthropic.Anthropic()
        return self._client


def _anthropic_errors() -> tuple[type[BaseException], ...]:
    """The SDK's error classes, most specific first, or none when the SDK is not installed.

    ``except ()`` catches nothing, so a fake client in a test needs no SDK. RateLimitError is a kind of
    APIStatusError, which is why the order matters in ``_describe_api_error``.
    """
    try:
        import anthropic
    except ImportError:
        return ()
    return (anthropic.RateLimitError, anthropic.APIStatusError, anthropic.APIConnectionError)


def _describe_api_error(error: BaseException) -> str:
    rate_limit, status, connection = _anthropic_errors()
    if isinstance(error, rate_limit):
        return "The model service is rate limiting requests. Try again shortly."
    if isinstance(error, status):
        return f"The model service returned an error (HTTP {getattr(error, 'status_code', '?')})."
    if isinstance(error, connection):
        return "Could not reach the model service."
    return "The model call failed."


def _parse_draft(message: Any) -> SqlDraft:
    # A refusal has no JSON to read, so check it before looking at the content.
    if message.stop_reason == "refusal":
        raise AgentError("The model declined to answer this question.")
    text = next((block.text for block in message.content if block.type == "text"), None)
    if text is None:
        raise AgentError("The model returned no text.")
    try:
        reply = json.loads(text)
        return SqlDraft(sql=str(reply["sql"]).strip(), rationale=str(reply["rationale"]))
    except (json.JSONDecodeError, KeyError, TypeError) as error:
        raise AgentError("The model reply was not the expected JSON.") from error


class OfflineLLM:
    """No model: match the question to a benchmark question and return that question's gold SQL."""

    mode = OFFLINE_MODE
    model = "none"

    def __init__(self, questions: list[BenchmarkQuestion], threshold: float = OFFLINE_THRESHOLD):
        self._questions = questions
        self._threshold = threshold
        self._tokens = [tokenise(q.question) for q in questions]
        self._index = BM25(self._tokens)

    def draft_sql(self, request: SqlRequest) -> SqlDraft:
        if request.error:
            return SqlDraft("", "Offline mode returns stored benchmark SQL and cannot repair a query.")
        index, similarity = self._best_match(request.question)
        if similarity < self._threshold:
            return SqlDraft("", "Offline mode answers only the benchmark questions, and this is not one of them.")
        match = self._questions[index]
        return SqlDraft(match.gold_sql, f"Matched benchmark question {match.id} (similarity {similarity:.2f}).")

    def _best_match(self, question: str) -> tuple[int, float]:
        """The closest benchmark question and a similarity in [0, 1]; 1.0 means the same words."""
        query = tokenise(question)
        wanted = set(query)
        similarities = []
        for i, tokens in enumerate(self._tokens):
            # A raw BM25 score is unbounded, so divide by what this benchmark question scores against itself.
            ceiling = self._index.score(tokens, i)
            coverage = len(wanted & set(tokens)) / len(wanted) if wanted else 0.0
            similarities.append(self._index.score(query, i) / ceiling * coverage if ceiling else 0.0)
        best = max(range(len(similarities)), key=similarities.__getitem__)
        return best, similarities[best]
