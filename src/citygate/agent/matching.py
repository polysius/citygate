"""Whether two questions ask the same thing, for the offline path that only holds stored answers.

A similarity score cannot do this: "highest" and "lowest", or 2023 and 2024, differ by one word in an
otherwise identical question. So two questions match only when the same words are left once the words
that cannot change an answer are removed. Anything unrecognised makes them differ.
"""

from __future__ import annotations

import re

# Deliberately short. "not", "how many", "why", "or" and "per" all change an answer, so they stay.
FILLER = frozenset([
    "a", "an", "the", "of", "in", "on", "at", "is", "are", "was", "were", "be", "been", "there", "do", "does",
    "did", "has", "have", "had", "what", "which", "me", "please", "tell", "show", "s",
])

SYNONYMS = {
    "biggest": "highest",
    "greatest": "highest",
    "largest": "highest",
    "maximum": "highest",
    "smallest": "lowest",
    "minimum": "lowest",
}

# Numbers keep their sign and decimals; words may be in any script, so that none is silently dropped.
_TOKEN = re.compile(r"(?<!\w)-?\d+(?:\.\d+)?|\d+|[^\W\d_]+")


def meaning(question: str) -> tuple[str, ...]:
    """The words of ``question`` that decide its answer, in an order that ignores how it was phrased."""
    text = re.sub(r"\bsend[- ]out\b", "sendout", question.lower())
    words = (_singular(word) for word in _TOKEN.findall(text) if word not in FILLER)
    return tuple(sorted(SYNONYMS.get(word, word) for word in words))


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
