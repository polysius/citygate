"""The course as typed data: sections of units of lessons of exercises, read from ``curriculum/*.json``.

Parsing a file through these models is the schema check, so a bad exercise fails at load time
instead of in the middle of a lesson.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

CURRICULUM_DIR = Path(__file__).parent / "curriculum"
FILL_BLANK = "___"


class CurriculumError(ValueError):
    """A curriculum file does not match the schema."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class _ExerciseBase(_Frozen):
    id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    explain: str = Field(min_length=1)
    concepts: tuple[str, ...] = Field(min_length=1)  # tags the review score is kept under


class ChoiceExercise(_ExerciseBase):
    type: Literal["choice"]
    options: tuple[str, ...] = Field(min_length=2)
    answer: int  # index into options

    @model_validator(mode="after")
    def _answer_is_an_option(self) -> ChoiceExercise:
        if not 0 <= self.answer < len(self.options):
            raise ValueError(f"answer {self.answer} is not an index of the options")
        if len(set(self.options)) != len(self.options):
            raise ValueError("options must be distinct")
        return self


class FillExercise(_ExerciseBase):
    type: Literal["fill"]
    code: str  # text with exactly one blank
    accepted: tuple[str, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_blank(self) -> FillExercise:
        if self.code.count(FILL_BLANK) != 1:
            raise ValueError(f"code must contain exactly one {FILL_BLANK}")
        return self


class OrderExercise(_ExerciseBase):
    type: Literal["order"]
    lines: tuple[str, ...] = Field(min_length=2)  # in the correct order; the player shuffles them


class MatchExercise(_ExerciseBase):
    type: Literal["match"]
    pairs: tuple[tuple[str, str], ...] = Field(min_length=2)

    @model_validator(mode="after")
    def _distinct_sides(self) -> MatchExercise:
        for side in (0, 1):
            if len({pair[side] for pair in self.pairs}) != len(self.pairs):
                raise ValueError("each side of a match must be distinct")
        return self


class SqlExercise(_ExerciseBase):
    """The learner writes a SELECT; it is graded by comparing its rows with the gold SQL's rows."""

    type: Literal["sql"]
    gold_sql: str = Field(min_length=1)


class LiveExercise(_ExerciseBase):
    """A choice question built at session start from the latest run's tables, by a registered generator.

    ``prompt`` and ``explain`` here are a fallback description; the generator writes the real ones.
    """

    type: Literal["live"]
    generator: str = Field(min_length=1)


Exercise = Annotated[
    ChoiceExercise | FillExercise | OrderExercise | MatchExercise | SqlExercise | LiveExercise,
    Field(discriminator="type"),
]
# What a learner can actually be asked: a live exercise is first turned into a choice.
PlayableExercise = ChoiceExercise | FillExercise | OrderExercise | MatchExercise | SqlExercise


class Lesson(_Frozen):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    teach: tuple[str, ...] = Field(min_length=1)
    exercises: tuple[Exercise, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _has_a_fixed_exercise(self) -> Lesson:
        # Live questions can be missing (no run yet), so a lesson must stand without them.
        if all(isinstance(e, LiveExercise) for e in self.exercises):
            raise ValueError("a lesson needs at least one exercise that is not live")
        return self


class Unit(_Frozen):
    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    lessons: tuple[Lesson, ...] = Field(min_length=1)


class Section(_Frozen):
    id: str = Field(min_length=1)
    order: int
    title: str = Field(min_length=1)
    blurb: str
    units: tuple[Unit, ...] = Field(min_length=1)


def all_lessons(section: Section) -> list[Lesson]:
    return [lesson for unit in section.units for lesson in unit.lessons]


def all_exercises(sections: list[Section]) -> list[Exercise]:
    return [e for section in sections for lesson in all_lessons(section) for e in lesson.exercises]


def load_curriculum(directory: Path = CURRICULUM_DIR) -> list[Section]:
    """Every section in ``directory``, in course order. Raises CurriculumError for a bad file or a repeated id."""
    sections: list[Section] = []
    for path in sorted(directory.glob("*.json")):
        try:
            sections.append(Section.model_validate(json.loads(path.read_text(encoding="utf-8"))))
        except (json.JSONDecodeError, ValidationError) as error:
            raise CurriculumError(f"{path.name}: {error}") from error
    sections.sort(key=lambda section: section.order)
    _require_unique_ids(sections)
    return sections


def _require_unique_ids(sections: list[Section]) -> None:
    ids = [section.id for section in sections]
    ids += [lesson.id for section in sections for lesson in all_lessons(section)]
    ids += [exercise.id for exercise in all_exercises(sections)]
    repeated = sorted(name for name, count in Counter(ids).items() if count > 1)
    if repeated:
        raise CurriculumError(f"ids used more than once: {repeated}")
