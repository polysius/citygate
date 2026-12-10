"""How well the learner knows each concept tag, and which ones are fading."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date

from citygate.academy.dates import days_between

DUE_THRESHOLD = 0.6  # below this effective strength a concept is due for review
CORRECT_GAIN = 0.3  # a right answer closes this share of the gap to 1
WRONG_KEEP = 0.5  # a wrong answer keeps this share of the strength


@dataclass(frozen=True)
class ConceptRecord:
    strength: float  # 0 to 1, as of last_day
    last_day: date
    seen: int
    correct: int


Mastery = dict[str, ConceptRecord]


def effective_strength(record: ConceptRecord, today: date) -> float:
    """Strength after forgetting. The half-life grows with strength, so well-known concepts fade slowly."""
    days = max(0, days_between(record.last_day, today))
    half_life_days = 1 + 6 * record.strength
    return record.strength * 0.5 ** (days / half_life_days)


def record_answer(mastery: Mastery, concepts: Iterable[str], correct: bool, today: date) -> Mastery:
    """A new mastery map with each concept updated; the input is left alone."""
    updated = dict(mastery)
    for concept in concepts:
        old = updated.get(concept)
        strength = effective_strength(old, today) if old else 0.0
        updated[concept] = ConceptRecord(
            strength=strength + (1 - strength) * CORRECT_GAIN if correct else strength * WRONG_KEEP,
            last_day=today,
            seen=(old.seen if old else 0) + 1,
            correct=(old.correct if old else 0) + (1 if correct else 0),
        )
    return updated


def due_concepts(mastery: Mastery, today: date) -> list[str]:
    """Concept tags due for review, weakest first (ties keep their order in ``mastery``)."""
    strengths = {concept: effective_strength(record, today) for concept, record in mastery.items()}
    due = [concept for concept, strength in strengths.items() if strength < DUE_THRESHOLD]
    return sorted(due, key=lambda concept: strengths[concept])
