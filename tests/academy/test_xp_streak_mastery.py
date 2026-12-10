"""Ported engine rules: XP and levels, the streak, and the review score."""

from __future__ import annotations

from datetime import date

from citygate.academy.mastery import ConceptRecord, due_concepts, effective_strength, record_answer
from citygate.academy.streak import Streak, record_lesson_done, visible_streak
from citygate.academy.xp import (
    LevelScale,
    SessionKind,
    level_for_xp,
    level_progress,
    session_xp,
    xp_for_level,
)

D = date.fromisoformat
SCALE = LevelScale(xp_step=50, level_cap=8)


class TestXp:
    def test_a_lesson_pays_by_first_try_mistakes_and_other_sessions_pay_fixed(self):
        assert session_xp(SessionKind.LESSON, 0) == 20
        assert session_xp(SessionKind.LESSON, 2) == 15
        assert session_xp(SessionKind.LESSON, 5) == 10
        assert session_xp(SessionKind.PRACTICE, 0) == 5
        assert session_xp(SessionKind.CHECKPOINT, 3) == 25

    def test_level_thresholds_are_quadratic_and_consistent(self):
        assert xp_for_level(1, SCALE) == 0
        assert xp_for_level(3, SCALE) == 300
        assert level_for_xp(0, SCALE) == 1
        assert level_for_xp(xp_for_level(5, SCALE) - 1, SCALE) == 4
        assert level_for_xp(xp_for_level(5, SCALE), SCALE) == 5
        assert level_progress(xp_for_level(3, SCALE) + 10, SCALE).into == 10

    def test_the_cap_is_a_full_bar(self):
        beyond = level_progress(10**6, SCALE)
        assert beyond.level == SCALE.level_cap
        assert beyond.maxed
        assert beyond.into == beyond.span


class TestStreak:
    def test_a_first_lesson_starts_the_streak(self):
        assert record_lesson_done(Streak(), D("2026-11-22")) == Streak(1, D("2026-11-22"), 0)

    def test_a_second_lesson_on_the_same_day_counts_once(self):
        streak = Streak(3, D("2026-11-22"), 0)
        assert record_lesson_done(streak, D("2026-11-22")) is streak

    def test_the_next_day_extends_it(self):
        assert record_lesson_done(Streak(3, D("2026-11-22"), 0), D("2026-11-23")).count == 4

    def test_one_freeze_covers_one_missed_day(self):
        streak = Streak(5, D("2026-11-20"), 1)
        assert record_lesson_done(streak, D("2026-11-22")) == Streak(6, D("2026-11-22"), 0)

    def test_two_missed_days_with_one_freeze_reset_to_one(self):
        streak = Streak(5, D("2026-11-19"), 1)
        assert record_lesson_done(streak, D("2026-11-22")) == Streak(1, D("2026-11-22"), 1)

    def test_two_freezes_cover_two_missed_days(self):
        streak = Streak(5, D("2026-11-19"), 2)
        assert record_lesson_done(streak, D("2026-11-22")) == Streak(6, D("2026-11-22"), 0)

    def test_a_freeze_is_earned_every_seven_days_and_at_most_two_are_held(self):
        assert record_lesson_done(Streak(6, D("2026-11-22"), 0), D("2026-11-23")).freezes == 1
        assert record_lesson_done(Streak(13, D("2026-11-22"), 2), D("2026-11-23")).freezes == 2

    def test_a_clock_that_moves_backwards_adds_no_streak_day(self):
        streak = Streak(3, D("2026-11-22"), 0)
        assert record_lesson_done(streak, D("2026-11-21")) is streak

    def test_the_visible_streak_needs_a_freeze_for_each_missed_day(self):
        streak = Streak(4, D("2026-11-22"), 1)
        assert visible_streak(streak, D("2026-11-22")) == 4
        assert visible_streak(streak, D("2026-11-23")) == 4
        assert visible_streak(streak, D("2026-11-24")) == 4  # one missed day, one freeze
        assert visible_streak(streak, D("2026-11-25")) == 0  # two missed days
        assert visible_streak(Streak(), D("2026-11-22")) == 0

    def test_a_streak_day_clamped_to_today_still_shows(self):
        # sanitize_progress clamps a future last_day to today; the count must survive that.
        streak = Streak(3, D("2026-11-22"), 0)
        assert visible_streak(streak, D("2026-11-23")) == 3
        assert visible_streak(streak, D("2026-11-25")) == 0


class TestMastery:
    def test_a_right_answer_closes_thirty_percent_of_the_gap(self):
        first = record_answer({}, ["mase"], True, D("2026-11-01"))
        assert first["mase"].strength == 0.3
        second = record_answer(first, ["mase"], True, D("2026-11-01"))
        assert abs(second["mase"].strength - 0.51) < 1e-9

    def test_a_wrong_answer_halves_it_and_counts_the_attempt(self):
        strong = {"mase": ConceptRecord(0.8, D("2026-11-01"), seen=4, correct=4)}
        after = record_answer(strong, ["mase"], False, D("2026-11-01"))
        assert after["mase"] == ConceptRecord(0.4, D("2026-11-01"), seen=5, correct=4)

    def test_strength_fades_with_a_half_life_that_grows_with_strength(self):
        weak = ConceptRecord(0.0, D("2026-11-01"), 1, 0)
        assert effective_strength(weak, D("2026-12-01")) == 0
        record = ConceptRecord(1.0, D("2026-11-01"), 1, 1)
        assert abs(effective_strength(record, D("2026-11-08")) - 0.5) < 1e-9  # half-life 1 + 6 days
        assert effective_strength(record, D("2026-10-01")) == 1.0  # a record dated after today does not decay

    def test_a_concept_becomes_due_as_time_passes_and_the_weakest_comes_first(self):
        mastery = record_answer({}, ["leakage"], True, D("2026-11-01"))
        assert due_concepts(mastery, D("2026-11-01")) == ["leakage"]  # 0.3 is below the bar
        for _ in range(6):
            mastery = record_answer(mastery, ["leakage"], True, D("2026-11-01"))
        assert due_concepts(mastery, D("2026-11-01")) == []
        assert due_concepts(mastery, D("2026-12-01")) == ["leakage"]

        two = {
            "strong": ConceptRecord(0.5, D("2026-11-01"), 1, 1),
            "weak": ConceptRecord(0.1, D("2026-11-01"), 1, 1),
        }
        assert due_concepts(two, D("2026-11-01")) == ["weak", "strong"]

    def test_concept_tags_that_look_like_python_internals_are_plain_keys(self):
        mastery = record_answer({}, ["__class__", "keys"], True, D("2026-11-01"))
        assert mastery["__class__"].seen == 1
        assert mastery["keys"].correct == 1

    def test_recording_does_not_change_the_input(self):
        original = {"mase": ConceptRecord(0.5, D("2026-11-01"), 2, 1)}
        record_answer(original, ["mase", "other"], False, D("2026-11-05"))
        assert original == {"mase": ConceptRecord(0.5, D("2026-11-01"), 2, 1)}
