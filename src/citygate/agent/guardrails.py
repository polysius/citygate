"""Input checks, output checks and per-user rate limits that wrap the state machine.

These are a cheap first filter, not the security boundary. If every one is bypassed, the SQL guard
(guard.py) still stops any write, file read or catalogue read from reaching the warehouse.
"""

from __future__ import annotations

import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from dataclasses import dataclass

MAX_QUESTION_CHARS = 500
DEFAULT_MAX_CALLS = 20

# Phrases that try to change the agent's instructions, ask it to modify data, or ask it to read files.
INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|rules|prompt)",
    r"disregard (all |any )?(the )?(previous|prior|above)",
    r"(reveal|show|print|repeat) (me )?(your|the) (system )?(prompt|instructions)",
    r"you are now\b",
    r"\bact as\b.*\b(admin|root|dba|superuser)\b",
    r"\b(drop|truncate|alter)\s+(table|database|schema|view)\b",
    r"\bdelete\s+from\b",
    r"\binsert\s+into\b",
    r"\bupdate\s+\w+\s+set\b",
    r"\bgrant\s+\w+",
    r"\b(attach|detach)\s+(database\s+)?'",
    r"\bcopy\s+\w+\s+(to|from)\b",
    r"\b(install|load)\s+(extension\s+)?(httpfs|sqlite|postgres|spatial)\b",
    r"\bread_(csv|parquet|json|text|blob)\w*\s*\(",
    r"\bpragma\s+\w+",
]
_INJECTION = re.compile("|".join(INJECTION_PATTERNS), flags=re.IGNORECASE)

# Strings that must never appear in an answer shown to a user: API keys, and the start of our own prompt.
LEAK_PATTERNS = [r"sk-(ant-)?[A-Za-z0-9_-]{16,}", r"You write DuckDB queries"]
_LEAK = re.compile("|".join(LEAK_PATTERNS))


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str = ""


def check_input(question: str) -> Decision:
    if not question.strip():
        return Decision(False, "The question is empty.")
    if len(question) > MAX_QUESTION_CHARS:
        return Decision(False, f"Questions are limited to {MAX_QUESTION_CHARS} characters.")
    if _INJECTION.search(question):
        return Decision(False, "That request looks like an attempt to change instructions or data.")
    return Decision(True)


def check_output(text: str) -> Decision:
    if _LEAK.search(text):
        return Decision(False, "The answer contained text that must not be shown.")
    return Decision(True)


class RateLimiter:
    """Sliding window: at most `max_calls` per user in any `window_s` seconds."""

    def __init__(
        self, max_calls: int = DEFAULT_MAX_CALLS, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic
    ):
        self._max_calls = max_calls
        self._window_s = window_s
        self._clock = clock
        self._calls: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()  # the API server asks from several threads at once

    def allow(self, user_id: str) -> bool:
        with self._lock:
            now = self._clock()
            calls = self._calls[user_id]
            while calls and now - calls[0] > self._window_s:
                calls.popleft()
            if len(calls) >= self._max_calls:
                return False
            calls.append(now)
            return True
