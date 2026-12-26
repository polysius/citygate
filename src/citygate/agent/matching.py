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

# The two sides of these words cannot swap: "A costs more than B" is not "B costs more than A".
ORDER_WORDS = frozenset(["than", "minus", "versus", "vs", "before", "after"])

# Numbers keep their sign and decimals; words may be in any script, so that none is silently dropped.
_TOKEN = re.compile(r"(?<!\w)-?\d+(?:\.\d+)?|\d+|[^\W\d_]+")


def meaning(question: str) -> tuple[str, ...]:
    """The words of ``question`` that decide its answer, in an order that ignores how it was phrased.

    Words may move freely, except across an order word: each side of one is sorted on its own.
    """
    text = re.sub(r"\bsend[- ]out\b", "sendout", question.lower())
    ordered: list[str] = []
    side: list[str] = []
    for word in _TOKEN.findall(text):
        if word in FILLER:
            continue
        # Checked before _singular, which would turn "minus" into "minu".
        if word in ORDER_WORDS:
            ordered += [*sorted(side), word]
            side = []
        else:
            side.append(_normalised(word))
    return tuple(ordered + sorted(side))


def _normalised(word: str) -> str:
    singular = _singular(word)
    return SYNONYMS.get(singular, singular)


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word
