"""Plain-language questions over the whole twin: the gold tables and every artifact table a run writes.

Ported from nl-analytics-agent (Postgres, LangGraph) to DuckDB and a plain Python state machine.
"""

from citygate.agent.agent import Agent
from citygate.agent.answer import Answer, DocHit, DocSearcher, Status
from citygate.agent.benchmark import BenchmarkQuestion, load_questions
from citygate.agent.llm import AgentError, AnthropicLLM, LLMClient, OfflineLLM

__all__ = [
    "Agent", "AgentError", "Answer", "AnthropicLLM", "BenchmarkQuestion", "DocHit", "DocSearcher",
    "LLMClient", "OfflineLLM", "Status", "load_questions",
]
