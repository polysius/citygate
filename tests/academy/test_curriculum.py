"""The shipped course: every file matches the schema, tags are shared, and every SQL exercise runs."""

from __future__ import annotations

import json
from collections import Counter
from typing import ClassVar

import pytest
from pydantic import ValidationError

from citygate.academy.curriculum import (
    CURRICULUM_DIR,
    ChoiceExercise,
    CurriculumError,
    LiveExercise,
    Section,
    SqlExercise,
    all_exercises,
    all_lessons,
    load_curriculum,
)
from citygate.academy.live import GENERATORS
from citygate.academy.sql_grading import GRADED_TABLES, _run_guarded, _sorts_rows

EXPECTED_SECTIONS = ["lakehouse", "forecasting", "supply", "assets", "inspection", "recommenders", "filings"]


@pytest.fixture(scope="module")
def sections() -> list[Section]:
    return load_curriculum()


def test_the_course_has_the_seven_sections_in_order(sections):
    assert [s.id for s in sections] == EXPECTED_SECTIONS
    assert [s.order for s in sections] == list(range(1, 8))


def test_every_file_validates_against_the_schema():
    files = sorted(CURRICULUM_DIR.glob("*.json"))
    assert len(files) == len(EXPECTED_SECTIONS)
    for path in files:
        Section.model_validate(json.loads(path.read_text(encoding="utf-8")))


def test_each_section_has_about_three_lessons_of_five_to_nine_exercises(sections):
    for section in sections:
        lessons = all_lessons(section)
        assert len(lessons) == 3
        for lesson in lessons:
            assert 5 <= len(lesson.exercises) <= 9, lesson.id


def test_every_lesson_can_be_played_without_a_run(sections):
    for lesson in (lesson for s in sections for lesson in all_lessons(s)):
        assert any(not isinstance(e, LiveExercise) for e in lesson.exercises), lesson.id


def test_every_concept_tag_is_used_by_at_least_two_exercises(sections):
    uses = Counter(tag for exercise in all_exercises(sections) for tag in exercise.concepts)
    assert [tag for tag, count in uses.items() if count < 2] == []


def test_every_exercise_type_is_used(sections):
    assert {e.type for e in all_exercises(sections)} == {"choice", "fill", "order", "match", "sql", "live"}


def test_every_live_exercise_names_a_registered_generator(sections):
    names = {e.generator for e in all_exercises(sections) if isinstance(e, LiveExercise)}
    assert names
    assert names <= set(GENERATORS)


def test_a_lesson_with_sql_exercises_teaches_the_sql_it_needs(sections):
    for lesson in (lesson for s in sections for lesson in all_lessons(s)):
        if any(isinstance(e, SqlExercise) for e in lesson.exercises):
            assert any("SQL" in paragraph for paragraph in lesson.teach), lesson.id


def test_the_right_choice_is_not_always_first(sections):
    positions = Counter(e.answer for e in all_exercises(sections) if isinstance(e, ChoiceExercise))
    assert len(positions) >= 3
    assert positions[0] < sum(positions.values()) * 0.6


def test_every_gold_sql_passes_the_guard_and_runs_on_the_real_gold_tables(sections, real_gold):
    sql_exercises = [e for e in all_exercises(sections) if isinstance(e, SqlExercise)]
    assert len(sql_exercises) >= 6
    for exercise in sql_exercises:
        result = _run_guarded(exercise.gold_sql, real_gold)
        assert result.rows, exercise.id
        assert not result.truncated, exercise.id
        if _sorts_rows(exercise.gold_sql):
            assert "LIMIT" in exercise.gold_sql.upper(), f"{exercise.id}: ordered gold should be a top-n query"


def test_gold_sql_only_names_tables_built_from_real_data(sections):
    from citygate.agent.guard import validate_select

    for exercise in (e for e in all_exercises(sections) if isinstance(e, SqlExercise)):
        assert validate_select(exercise.gold_sql, set(GRADED_TABLES)).tables <= GRADED_TABLES


class TestSchemaRejectsBadExercises:
    base: ClassVar[dict] = {"id": "x", "prompt": "p", "explain": "e", "concepts": ["c"]}

    @pytest.mark.parametrize(
        "body",
        [
            {"type": "choice", "options": ["a", "b"], "answer": 2},
            {"type": "choice", "options": ["a", "a"], "answer": 0},
            {"type": "fill", "code": "no blank", "accepted": ["x"]},
            {"type": "fill", "code": "___ and ___", "accepted": ["x"]},
            {"type": "order", "lines": ["only one"]},
            {"type": "match", "pairs": [["a", "1"], ["a", "2"]]},
            {"type": "sql"},
            {"type": "unknown"},
        ],
    )
    def test_a_malformed_exercise_is_refused(self, body):
        from pydantic import TypeAdapter

        from citygate.academy.curriculum import Exercise

        with pytest.raises(ValidationError):
            TypeAdapter(Exercise).validate_python({**self.base, **body})

    def test_a_concept_free_exercise_is_refused(self):
        from pydantic import TypeAdapter

        from citygate.academy.curriculum import Exercise

        with pytest.raises(ValidationError):
            TypeAdapter(Exercise).validate_python({**self.base, "concepts": [], "type": "order", "lines": ["a", "b"]})

    def test_a_repeated_id_is_refused_when_loading(self, tmp_path):
        section = {
            "id": "s", "order": 1, "title": "t", "blurb": "",
            "units": [{"id": "u", "title": "u", "lessons": [{
                "id": "l", "title": "l", "teach": ["t"],
                "exercises": [
                    {**self.base, "type": "order", "lines": ["a", "b"]},
                    {**self.base, "type": "order", "lines": ["a", "b"]},
                ],
            }]}],
        }
        (tmp_path / "01.json").write_text(json.dumps(section), encoding="utf-8")
        with pytest.raises(CurriculumError, match=r"more than once"):
            load_curriculum(tmp_path)

    def test_a_file_that_is_not_json_is_named_in_the_error(self, tmp_path):
        (tmp_path / "broken.json").write_text("{", encoding="utf-8")
        with pytest.raises(CurriculumError, match=r"broken\.json"):
            load_curriculum(tmp_path)


def test_the_supply_course_tells_a_capacity_ceiling_from_a_planning_choice(sections):
    exercise = next(e for e in all_exercises(sections) if e.id == "supply-rule-of-thumb-q13")
    assert "Today's contracted capacity rules R2 out" in exercise.options[exercise.answer]
