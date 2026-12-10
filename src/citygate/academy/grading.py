"""Grading one answer. Choice, fill, order and match are pure; a SQL answer needs the warehouse it runs on."""

from __future__ import annotations

import re
from dataclasses import dataclass

from citygate.academy.curriculum import (
    ChoiceExercise,
    FillExercise,
    MatchExercise,
    OrderExercise,
    PlayableExercise,
    SqlExercise,
)
from citygate.academy.sql_grading import grade_sql
from citygate.core.warehouse import Warehouse


@dataclass(frozen=True)
class ChoiceAnswer:
    index: int


@dataclass(frozen=True)
class FillAnswer:
    text: str


@dataclass(frozen=True)
class OrderAnswer:
    lines: tuple[str, ...]


@dataclass(frozen=True)
class MatchAnswer:
    pairs: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class SqlAnswer:
    sql: str


Answer = ChoiceAnswer | FillAnswer | OrderAnswer | MatchAnswer | SqlAnswer


def _squash(text: str) -> str:
    """Whitespace collapsed and case ignored: ``Gold`` and ``gold`` are the same answer."""
    return re.sub(r"\s+", " ", text.strip()).casefold()


def is_correct(exercise: PlayableExercise, answer: Answer, warehouse: Warehouse | None = None) -> bool:
    """An answer of the wrong kind for the exercise is simply incorrect."""
    match exercise, answer:
        case ChoiceExercise(), ChoiceAnswer(index):
            return index == exercise.answer
        case FillExercise(), FillAnswer(text):
            return grade_fill(exercise, text)
        case OrderExercise(), OrderAnswer(lines):
            return grade_order(exercise, lines)
        case MatchExercise(), MatchAnswer(pairs):
            return grade_match(exercise, pairs)
        case SqlExercise(), SqlAnswer(sql):
            if warehouse is None:
                raise ValueError("a SQL exercise is graded against a warehouse")
            return grade_sql(exercise, sql, warehouse)
        case _:
            return False


def grade_fill(exercise: FillExercise, text: str) -> bool:
    given = _squash(text)
    return given != "" and any(_squash(accepted) == given for accepted in exercise.accepted)


def grade_order(exercise: OrderExercise, lines: tuple[str, ...] | list[str]) -> bool:
    return tuple(lines) == exercise.lines


def grade_match(exercise: MatchExercise, pairs: tuple[tuple[str, str], ...] | list[tuple[str, str]]) -> bool:
    # Comparing whole sorted lists means every left item is used exactly once, so repeating a known pair fails.
    return sorted(pairs) == sorted(exercise.pairs)


def describe_answer(exercise: PlayableExercise) -> str:
    """The right answer as text, shown when the learner is wrong."""
    match exercise:
        case ChoiceExercise():
            return exercise.options[exercise.answer]
        case FillExercise():
            return exercise.accepted[0]
        case OrderExercise():
            return "\n".join(exercise.lines)
        case MatchExercise():
            return "\n".join(f"{left} = {right}" for left, right in exercise.pairs)
        case SqlExercise():
            return exercise.gold_sql
