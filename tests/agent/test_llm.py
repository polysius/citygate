"""AnthropicLLM against a fake client (no SDK, no network), and the offline matcher."""

from __future__ import annotations

import inspect
import json
import sys
from types import SimpleNamespace

import pytest

from citygate.agent import llm as llm_module
from citygate.agent.benchmark import load_questions
from citygate.agent.llm import AgentError, AnthropicLLM, OfflineLLM, SqlRequest
from citygate.agent.matching import meaning

REQUEST = SqlRequest(
    question="How many assets?", system="You are a SQL writer.", user="Schema: ...\nQuestion: How many assets?"
)


class FakeClient:
    """Records what it is sent and returns a canned reply, shaped like ``client.beta.messages``."""

    def __init__(self, reply=None, error=None):
        self.requests: list[dict] = []
        self._reply, self._error = reply, error
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        if self._error:
            raise self._error
        return self._reply


def text_reply(payload: dict | str, stop_reason: str = "end_turn"):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])


def test_the_request_has_the_exact_shape_the_api_expects():
    client = FakeClient(text_reply({"sql": "SELECT 1", "rationale": "because"}))
    AnthropicLLM(client).draft_sql(REQUEST)

    (sent,) = client.requests
    assert sent["model"] == "claude-opus-5-5"
    assert sent["max_tokens"] == 16000
    assert sent["betas"] == ["server-side-fallback-2026-07-01"]
    assert sent["fallbacks"] == "default"
    assert sent["output_config"]["effort"] == "medium"
    output_format = sent["output_config"]["format"]
    assert output_format["type"] == "json_schema"
    assert output_format["schema"]["required"] == ["sql", "rationale"]
    assert output_format["schema"]["additionalProperties"] is False
    assert set(output_format["schema"]["properties"]) == {"sql", "rationale"}
    assert sent["system"] == REQUEST.system
    assert sent["messages"] == [{"role": "user", "content": REQUEST.user}]


def test_the_request_has_no_thinking_temperature_or_prefill():
    client = FakeClient(text_reply({"sql": "SELECT 1", "rationale": "r"}))
    AnthropicLLM(client).draft_sql(REQUEST)

    (sent,) = client.requests
    assert not {"thinking", "temperature", "top_p", "top_k"} & set(sent)
    assert [m["role"] for m in sent["messages"]] == ["user"]  # no assistant turn to prefill the reply


def test_the_reply_is_read_from_the_first_text_block():
    reply = SimpleNamespace(stop_reason="end_turn", content=[
        SimpleNamespace(type="thinking", thinking="ignored"),
        SimpleNamespace(
            type="text", text=json.dumps({"sql": " SELECT count(*) FROM dim_asset ", "rationale": "count"})
        ),
    ])
    draft = AnthropicLLM(FakeClient(reply)).draft_sql(REQUEST)
    assert draft.sql == "SELECT count(*) FROM dim_asset" and draft.rationale == "count"


def test_a_refusal_is_an_agent_error_and_its_content_is_never_read():
    reply = SimpleNamespace(stop_reason="refusal", content=[])  # an empty list would break a read of content[0]
    with pytest.raises(AgentError, match="declined"):
        AnthropicLLM(FakeClient(reply)).draft_sql(REQUEST)


@pytest.mark.parametrize("text", ["not json", json.dumps({"sql": "SELECT 1"}), json.dumps(["SELECT 1"])])
def test_a_reply_that_is_not_the_expected_json_is_an_agent_error(text):
    with pytest.raises(AgentError, match="expected JSON"):
        AnthropicLLM(FakeClient(text_reply(text))).draft_sql(REQUEST)


def test_a_reply_without_a_text_block_is_an_agent_error():
    with pytest.raises(AgentError, match="no text"):
        AnthropicLLM(FakeClient(SimpleNamespace(stop_reason="end_turn", content=[]))).draft_sql(REQUEST)


@pytest.fixture
def fake_anthropic(monkeypatch):
    """A stand-in for the SDK's error classes, with the SDK's real inheritance: rate limit is a status error."""

    class APIError(Exception):
        pass

    class APIConnectionError(APIError):
        pass

    class APIStatusError(APIError):
        def __init__(self, message="", status_code=500):
            super().__init__(message)
            self.status_code = status_code

    class RateLimitError(APIStatusError):
        pass

    module = SimpleNamespace(
        APIConnectionError=APIConnectionError, APIStatusError=APIStatusError, RateLimitError=RateLimitError
    )
    monkeypatch.setitem(sys.modules, "anthropic", module)
    return module


@pytest.mark.parametrize(
    ("error_name", "message"),
    [
        ("RateLimitError", "rate limiting"),  # must not be reported as a generic status error
        ("APIStatusError", "HTTP 500"),
        ("APIConnectionError", "Could not reach"),
    ],
)
def test_sdk_errors_become_agent_errors_in_the_right_order(fake_anthropic, error_name, message):
    client = FakeClient(error=getattr(fake_anthropic, error_name)("boom"))
    with pytest.raises(AgentError, match=message):
        AnthropicLLM(client).draft_sql(REQUEST)


def test_an_error_that_is_not_from_the_sdk_is_not_swallowed(fake_anthropic):
    with pytest.raises(KeyError):
        AnthropicLLM(FakeClient(error=KeyError("bug"))).draft_sql(REQUEST)


def test_without_the_sdk_installed_the_error_says_how_to_get_it(monkeypatch):
    monkeypatch.setitem(sys.modules, "anthropic", None)  # makes `import anthropic` raise ImportError
    with pytest.raises(AgentError, match="uv sync --extra llm"):
        AnthropicLLM().draft_sql(REQUEST)


def test_the_client_never_reads_or_stores_a_key():
    source = inspect.getsource(llm_module)
    assert "os.environ" not in source and "getenv" not in source and "api_key" not in source


def test_the_live_client_reports_live_mode():
    assert AnthropicLLM(FakeClient(text_reply({"sql": "SELECT 1", "rationale": "r"}))).mode == "live"


# --- the offline matcher ---------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def offline():
    return OfflineLLM(load_questions())


def draft(offline, question):
    return offline.draft_sql(SqlRequest(question=question, system="", user=""))


def test_every_benchmark_question_maps_to_its_own_gold_sql(offline):
    for question in load_questions():
        assert draft(offline, question.question).sql == question.gold_sql, question.id


@pytest.mark.parametrize(
    "question",
    [
        "What is the capital of France?",
        "Which month has the cheapest weather?",
        "What was the average outage duration of the peaking plants?",
        "How many flights left Logan airport in 2024?",
        "gas",
    ],
)
def test_an_unknown_question_is_declined_not_guessed(offline, question):
    reply = draft(offline, question)
    assert reply.sql == ""
    assert "cannot" in reply.rationale or "only the benchmark" in reply.rationale


def test_a_near_paraphrase_still_finds_its_benchmark_question(offline):
    reply = draft(offline, "Which month of the plan has the largest nomination?")
    assert "Matched benchmark question q21" in reply.rationale


# A bag-of-words similarity score cannot tell these from the stored question they resemble.
@pytest.mark.parametrize(
    "question",
    [
        "Which plan month has the lowest nomination?",
        "What was the coldest day in 2023?",
        "What was the total commercial send-out in January 2025?",
        "Which supply strategy has the highest expected cost?",
        "Which month of the plan does not have the highest nomination?",
        "How many compressor units are in alert?",
    ],
)
def test_a_question_that_means_something_else_is_declined(offline, question):
    reply = draft(offline, question)
    assert reply.sql == ""
    assert "No stored question matches" in reply.rationale


@pytest.mark.parametrize(
    ("question", "stored_id"),
    [
        ("which month of the plan has the BIGGEST nomination", "q21"),
        ("Please tell me the coldest day in 2024.", "q02"),
        ("In 2024, what was the coldest day?", "q02"),
        ("Which compressor unit is in alert?", "q26"),
        ("What was the total residential sendout in January 2025?", "q01"),
    ],
)
def test_a_reworded_question_with_the_same_meaning_still_matches(offline, question, stored_id):
    assert f"Matched benchmark question {stored_id}" in draft(offline, question).rationale


def test_swapping_the_sides_of_a_comparison_changes_the_meaning():
    assert meaning("Does the rule of thumb cost more than the optimised plan?") != meaning(
        "Does the optimised plan cost more than the rule of thumb?"
    )
    assert meaning("How many days in 2024 had more than 40 heating degree days?") != meaning(
        "How many days in 40 had more than 2024 heating degree days?"
    )


@pytest.mark.parametrize("order_word", ["minus", "versus", "vs", "before", "after"])
def test_every_order_word_keeps_its_sides_apart(order_word):
    assert meaning(f"forecast {order_word} actual send-out") != meaning(f"actual send-out {order_word} forecast")


def test_words_still_move_freely_on_one_side_of_a_comparison():
    assert meaning("How many days in 2024 had more than 40 heating degree days?") == meaning(
        "In 2024, how many days had more than 40 heating degree days?"
    )


def test_the_offline_client_cannot_repair(offline):
    request = SqlRequest(
        question=load_questions()[0].question, system="", user="", previous_sql="SELECT 1", error="boom"
    )
    assert offline.draft_sql(request).sql == ""


def test_the_offline_client_says_it_is_not_a_model(offline):
    assert offline.mode == "offline-benchmark" and offline.model == "none"
