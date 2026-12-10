from __future__ import annotations

import copy
import json
from dataclasses import replace
from datetime import date

from citygate.academy.mastery import ConceptRecord, record_answer
from citygate.academy.progress import (
    FinishedSession,
    LessonRecord,
    Progress,
    apply_finished_session,
    checkpoint_exercises,
    is_checkpoint_available,
    is_lesson_unlocked,
    is_section_unlocked,
    next_lesson,
    practicable_due_concepts,
    practice_exercises,
    progress_to_json,
    sanitize_progress,
)
from citygate.academy.session import Result
from citygate.academy.store import load_progress, progress_path, save_progress
from citygate.academy.streak import Streak, visible_streak
from citygate.academy.warmup_ledger import WarmupRecord
from citygate.academy.xp import SessionKind
from citygate.core.settings import Settings
from tests.academy.fakes import SECTIONS, choice

TODAY = date(2026, 11, 22)


def lesson_session(lesson_id: str, mistakes: int = 0, results: tuple[Result, ...] = ()) -> FinishedSession:
    return FinishedSession(SessionKind.LESSON, lesson_id, mistakes, results)


def checkpoint_session(section_id: str, mistakes: int) -> FinishedSession:
    return FinishedSession(SessionKind.CHECKPOINT, section_id, mistakes, ())


def finish_lessons(progress: Progress, *lesson_ids: str) -> Progress:
    for lesson_id in lesson_ids:
        progress = apply_finished_session(progress, lesson_session(lesson_id), TODAY).progress
    return progress


class TestReducer:
    def test_a_finished_lesson_adds_xp_today_and_a_streak_day(self):
        outcome = apply_finished_session(Progress(), lesson_session("a-l1", mistakes=1), TODAY)
        assert outcome.xp == 15
        assert outcome.progress.xp == 15
        assert outcome.progress.xp_by_day == {TODAY: 15}
        assert outcome.progress.streak.count == 1
        assert outcome.progress.lessons["a-l1"] == LessonRecord(completions=1, best_mistakes=1)

    def test_replaying_a_lesson_keeps_the_best_mistake_count(self):
        progress = apply_finished_session(Progress(), lesson_session("a-l1", mistakes=3), TODAY).progress
        progress = apply_finished_session(progress, lesson_session("a-l1", mistakes=1), TODAY).progress
        progress = apply_finished_session(progress, lesson_session("a-l1", mistakes=2), TODAY).progress
        assert progress.lessons["a-l1"] == LessonRecord(completions=3, best_mistakes=1)

    def test_review_scores_update_from_the_results(self):
        results = (Result(choice("e1", "leakage"), False), Result(choice("e2", "mase"), True))
        progress = apply_finished_session(Progress(), lesson_session("a-l1", results=results), TODAY).progress
        assert progress.mastery["mase"].strength == 0.3
        assert progress.mastery["leakage"].strength == 0.0

    def test_the_reducer_is_pure(self):
        before = Progress(
            xp=10,
            lessons={"a-l1": LessonRecord(1, 0)},
            streak=Streak(2, date(2026, 11, 21), 0),
            mastery={"mase": ConceptRecord(0.5, date(2026, 11, 20), 2, 1)},
            xp_by_day={date(2026, 11, 21): 10},
            warmups={date(2026, 11, 21): WarmupRecord(4, 6, True)},
        )
        snapshot = copy.deepcopy(before)
        results = (Result(choice("e1", "mase"), True), Result(choice("e2", "new"), False))
        apply_finished_session(before, lesson_session("a-l2", results=results), TODAY)
        apply_finished_session(before, checkpoint_session("a", 0), TODAY)
        assert before == snapshot

    def test_practice_pays_a_fixed_amount_and_changes_no_lesson_record(self):
        outcome = apply_finished_session(Progress(), FinishedSession(SessionKind.PRACTICE, None, 2, ()), TODAY)
        assert outcome.xp == 5
        assert outcome.progress.lessons == {}


class TestPath:
    def test_lessons_unlock_in_order_and_sections_by_checkpoint(self):
        progress = Progress()
        assert is_lesson_unlocked(progress, SECTIONS, 0, "a-l1")
        assert not is_lesson_unlocked(progress, SECTIONS, 0, "a-l2")
        assert not is_section_unlocked(progress, SECTIONS, 1)
        assert next_lesson(progress, SECTIONS)[1].id == "a-l1"

    def test_the_checkpoint_opens_after_every_lesson_and_passing_opens_the_next_section(self):
        progress = finish_lessons(Progress(), "a-l1", "a-l2", "a-l3")
        assert is_checkpoint_available(progress, SECTIONS, 0)
        assert next_lesson(progress, SECTIONS) is None  # only the checkpoint remains

        failed = apply_finished_session(progress, checkpoint_session("a", 4), TODAY)
        assert not failed.passed
        assert failed.xp == 0
        assert not is_section_unlocked(failed.progress, SECTIONS, 1)

        passed = apply_finished_session(progress, checkpoint_session("a", 3), TODAY)
        assert passed.passed
        assert passed.xp == 25
        assert is_section_unlocked(passed.progress, SECTIONS, 1)
        assert next_lesson(passed.progress, SECTIONS)[1].id == "b-l1"
        assert not is_checkpoint_available(passed.progress, SECTIONS, 0)

    def test_a_failed_checkpoint_still_records_what_was_missed(self):
        results = (Result(choice("e1", "purge-gap"), False),)
        failed = apply_finished_session(
            finish_lessons(Progress(), "a-l1", "a-l2", "a-l3"),
            FinishedSession(SessionKind.CHECKPOINT, "a", 4, results),
            TODAY,
        )
        assert "purge-gap" in failed.progress.mastery
        assert failed.progress.xp == 60  # only the three lessons paid

    def test_replaying_a_passed_checkpoint_pays_nothing(self):
        first = apply_finished_session(Progress(), checkpoint_session("a", 0), TODAY)
        assert first.xp == 25
        again = apply_finished_session(first.progress, checkpoint_session("a", 0), TODAY)
        assert again.passed
        assert again.xp == 0
        assert again.progress.xp == 25
        assert again.progress.passed_checkpoints == ("a",)

    def test_checkpoint_questions_spread_over_units_and_repeat(self):
        first = checkpoint_exercises(SECTIONS[0])
        assert len(first) == 10
        assert len({e.id for e in first}) == 10
        assert {e.id.split("-")[1] for e in first} == {"l1", "l2", "l3"}
        assert [e.id for e in checkpoint_exercises(SECTIONS[0])] == [e.id for e in first]


class TestPractice:
    def test_it_draws_only_from_finished_lessons(self):
        exercise = SECTIONS[0].units[0].lessons[0].exercises[0]
        done = apply_finished_session(
            Progress(), lesson_session("a-l1", mistakes=1, results=(Result(exercise, False),)), TODAY
        ).progress
        practice = practice_exercises(done, SECTIONS, TODAY, seed=1)
        assert practice
        assert all(e.id.startswith("a-l1") for e in practice)
        assert practice_exercises(Progress(), SECTIONS, TODAY, seed=1) == []

    def test_due_concepts_without_a_finished_lesson_to_practise_them_are_left_out(self):
        progress = finish_lessons(Progress(), "a-l1")
        progress = replace(
            progress, mastery=record_answer(record_answer({}, ["a-c1"], False, TODAY), ["renamed-away"], False, TODAY)
        )
        assert practicable_due_concepts(progress, SECTIONS, TODAY) == ["a-c1"]


class TestSanitize:
    def clean(self, saved: object) -> Progress:
        return sanitize_progress(saved, TODAY)

    def test_anything_that_is_not_a_version_one_save_is_a_fresh_start(self):
        for bad in (None, "text", 42, [], {}, {"version": 2}):
            assert self.clean(bad) == Progress()

    def test_a_good_save_round_trips_through_json(self):
        results = (Result(choice("e1", "mase"), True),)
        good = apply_finished_session(Progress(), lesson_session("a-l1", results=results), TODAY).progress
        good = replace(good, warmups={TODAY: WarmupRecord(5, 6, True)})
        assert self.clean(json.loads(json.dumps(progress_to_json(good)))) == good

    def test_each_bad_field_falls_back_to_its_default(self):
        saved = {"version": 1, "xp": "100", "daily_goal": -5, "lessons": None, "passed_checkpoints": {"a": 1},
                 "streak": None, "mastery": None, "xp_by_day": None}
        assert self.clean(saved) == Progress()

    def test_impossible_numbers_are_rejected(self):
        result = self.clean({"version": 1, "xp": float("inf"), "daily_goal": 0})
        assert result.xp == 0
        assert result.daily_goal == Progress().daily_goal
        assert self.clean({"version": 1, "xp": True}).xp == 0

    def test_a_streak_missing_its_freezes_is_repaired(self):
        saved = {"version": 1, "streak": {"count": 6, "last_day": "2026-11-22"}}
        assert self.clean(saved).streak == Streak(6, TODAY, 0)

    def test_bad_entries_are_dropped_and_good_neighbours_kept(self):
        result = self.clean({
            "version": 1,
            "lessons": {"good": {"completions": 2, "best_mistakes": 1}, "bad": "x"},
            "xp_by_day": {"2026-11-22": 30, "nonsense": 5},
            "mastery": {
                "ok": {"strength": 0.4, "last_day": "2026-11-22", "seen": 3, "correct": 2},
                "broken": {"strength": "high"},
            },
            "passed_checkpoints": ["s01", 7, None],
        })
        assert list(result.lessons) == ["good"]
        assert result.xp_by_day == {TODAY: 30}
        assert list(result.mastery) == ["ok"]
        assert result.passed_checkpoints == ("s01",)

    def test_a_future_or_impossible_streak_day_is_handled_safely(self):
        future = self.clean({"version": 1, "streak": {"count": 3, "last_day": "2027-06-01", "freezes": 0}})
        assert future.streak.last_day == TODAY
        assert visible_streak(future.streak, date(2026, 11, 23)) == 3
        assert visible_streak(future.streak, date(2026, 11, 25)) == 0
        for impossible in ("2026-13-45", "9999-99-99", "yesterday", 20261122):
            assert self.clean({"version": 1, "streak": {"count": 3, "last_day": impossible}}).streak == Streak()

    def test_a_warmup_ledger_cannot_be_forged(self):
        result = self.clean({"version": 1, "warmups": {
            "2026-11-21": {"correct": 2, "total": 6, "passed": True},  # the flag disagrees with the score
            "2026-11-22": {"correct": 6, "total": 6, "passed": True},
            "2030-01-01": {"correct": 6, "total": 6, "passed": True},  # in the future
        }})
        assert result.warmups == {
            date(2026, 11, 21): WarmupRecord(2, 6, False),
            TODAY: WarmupRecord(6, 6, True),
        }


class TestHostileSaves:
    def test_numbers_too_large_for_a_float_fall_back_instead_of_crashing(self):
        huge = 10**400
        saved = {
            "version": 1, "xp": huge, "daily_goal": huge,
            "lessons": {"a": {"completions": huge, "best_mistakes": huge}},
            "mastery": {"m": {"strength": huge, "last_day": "2026-11-22", "seen": huge, "correct": huge}},
            "streak": {"count": huge, "last_day": "2026-11-22", "freezes": huge},
            "xp_by_day": {"2026-11-22": huge},
        }
        result = sanitize_progress(saved, TODAY)
        assert result.xp == 0
        assert result.daily_goal == Progress().daily_goal
        assert result.streak == Streak(0, TODAY, 0)

    def test_a_file_nested_too_deeply_to_parse_is_a_fresh_start(self, tmp_path):
        path = tmp_path / "progress.json"
        path.write_text("[" * 100_000, encoding="utf-8")
        assert load_progress(path, TODAY) == Progress()


class TestStore:
    def test_progress_survives_a_save_and_load(self, tmp_path):
        path = progress_path(Settings(data_dir=tmp_path))
        assert path == tmp_path / "academy" / "progress.json"
        progress = apply_finished_session(Progress(), lesson_session("a-l1"), TODAY).progress
        save_progress(path, progress)
        assert load_progress(path, TODAY) == progress
        assert not list(path.parent.glob("*.tmp"))  # the temporary file was swapped in, not left behind

    def test_a_missing_or_corrupt_file_is_a_fresh_start(self, tmp_path):
        path = tmp_path / "academy" / "progress.json"
        assert load_progress(path, TODAY) == Progress()
        path.parent.mkdir()
        path.write_text("{not json", encoding="utf-8")
        assert load_progress(path, TODAY) == Progress()
        path.write_bytes(b"\xff\xfe\x00")
        assert load_progress(path, TODAY) == Progress()
