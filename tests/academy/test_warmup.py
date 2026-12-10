from __future__ import annotations

from collections import Counter
from dataclasses import replace
from datetime import date

from citygate.academy.mastery import record_answer
from citygate.academy.progress import FinishedSession, Progress, apply_finished_session
from citygate.academy.session import Result
from citygate.academy.warmup import apply_warmup, warmup_eligible, warmup_exercises
from citygate.academy.warmup_ledger import (
    WARMUP_LEDGER_DAYS,
    WarmupRecord,
    prune_warmups,
    warmup_streak,
)
from citygate.academy.xp import SessionKind
from tests.academy.fakes import SECTIONS, choice

TODAY = date(2026, 11, 22)


def with_lessons(*lesson_ids: str) -> Progress:
    progress = Progress()
    for lesson_id in lesson_ids:
        progress = apply_finished_session(
            progress, FinishedSession(SessionKind.LESSON, lesson_id, 0, ()), date(2026, 11, 1)
        ).progress
    return progress


def results(correct: int, total: int = 6) -> list[Result]:
    return [Result(choice(f"w{i}", f"w{i}"), i < correct) for i in range(total)]


class TestEligibility:
    def test_a_new_learner_is_not_blocked_by_a_warmup_with_no_questions(self):
        assert not warmup_eligible(Progress(), SECTIONS, TODAY)
        assert warmup_exercises(Progress(), SECTIONS, TODAY) == []

    def test_a_lesson_that_left_the_course_supplies_nothing(self):
        assert not warmup_eligible(with_lessons("gone-l1"), SECTIONS, TODAY)

    def test_a_lesson_record_with_no_completions_does_not_count(self):
        from citygate.academy.progress import LessonRecord

        progress = replace(Progress(), lessons={"a-l1": LessonRecord(0, 0)})
        assert not warmup_eligible(progress, SECTIONS, TODAY)

    def test_it_is_done_for_the_day_pass_or_fail_and_back_the_next_day(self):
        progress = with_lessons("a-l1")
        assert warmup_eligible(progress, SECTIONS, TODAY)
        after = apply_warmup(progress, results(0), TODAY).progress
        assert not warmup_eligible(after, SECTIONS, TODAY)
        assert warmup_eligible(after, SECTIONS, date(2026, 11, 23))


class TestQuestions:
    def test_six_distinct_questions_from_finished_lessons_only(self):
        picked = warmup_exercises(with_lessons("a-l1", "a-l2", "b-l1"), SECTIONS, TODAY)
        assert len(picked) == 6
        assert len({e.id for e in picked}) == 6
        assert all(e.id.split("-")[:2] in (["a", "l1"], ["a", "l2"], ["b", "l1"]) for e in picked)

    def test_the_same_questions_all_day_and_different_ones_on_another_day(self):
        progress = with_lessons("a-l1", "a-l2", "a-l3", "b-l1")
        today = [e.id for e in warmup_exercises(progress, SECTIONS, TODAY)]
        assert today == [e.id for e in warmup_exercises(progress, SECTIONS, TODAY)]
        other_days = {tuple(e.id for e in warmup_exercises(progress, SECTIONS, date(2026, 12, d))) for d in range(1, 8)}
        assert len(other_days | {tuple(today)}) > 1

    def test_at_most_two_come_from_one_lesson_when_there_are_enough_lessons(self):
        picked = warmup_exercises(with_lessons("a-l1", "a-l2", "a-l3", "b-l1"), SECTIONS, TODAY)
        per_lesson = Counter("-".join(e.id.split("-")[:2]) for e in picked)
        assert max(per_lesson.values()) <= 2

    def test_few_finished_lessons_still_give_six_questions(self):
        assert len(warmup_exercises(with_lessons("a-l1"), SECTIONS, TODAY)) == 5  # the lesson only has five
        assert len(warmup_exercises(with_lessons("a-l1", "a-l2"), SECTIONS, TODAY)) == 6

    def test_the_concepts_the_learner_knows_least_come_first(self):
        progress = with_lessons("a-l1", "a-l2", "a-l3", "b-l1")
        known = [f"a-c{i}" for i in (1, 2, 3, 4)]
        mastery = progress.mastery
        for _ in range(8):
            mastery = record_answer(mastery, known, True, TODAY)
        mastery = record_answer(mastery, ["a-c5"], False, TODAY)  # strength 0, below the unseen b-* concepts
        picked = warmup_exercises(replace(progress, mastery=mastery), SECTIONS, TODAY)
        assert [e.concepts for e in picked[:3]] == [("a-c5",)] * 3  # one per finished a-lesson


class TestPayout:
    def test_a_perfect_warmup_pays_each_answer_plus_both_bonuses(self):
        outcome = apply_warmup(Progress(), results(6), TODAY)
        assert (outcome.passed, outcome.perfect) == (True, True)
        assert outcome.xp == 6 * 2 + 10 + 5
        assert outcome.progress.xp_by_day == {TODAY: outcome.xp}

    def test_four_right_pass_without_the_perfect_bonus(self):
        outcome = apply_warmup(Progress(), results(4), TODAY)
        assert (outcome.passed, outcome.perfect) == (True, False)
        assert outcome.xp == 4 * 2 + 10

    def test_three_right_pay_per_answer_only_and_start_no_streak(self):
        outcome = apply_warmup(Progress(), results(3), TODAY)
        assert not outcome.passed
        assert outcome.xp == 6
        assert outcome.streak == 0

    def test_no_right_answers_pay_nothing_but_the_day_is_done(self):
        outcome = apply_warmup(Progress(), results(0), TODAY)
        assert outcome.xp == 0
        assert TODAY in outcome.progress.warmups

    def test_fewer_questions_need_every_one_right(self):
        assert apply_warmup(Progress(), results(2, total=2), TODAY).passed
        assert not apply_warmup(Progress(), results(1, total=2), TODAY).passed

    def test_the_streak_bonus_grows_by_a_day_and_is_capped(self):
        def after_days(count: int) -> int:
            warmups = {date(2026, 11, 22 - n): WarmupRecord(6, 6, True) for n in range(1, count + 1)}
            return apply_warmup(Progress(warmups=warmups), results(4), TODAY).xp - (4 * 2 + 10)

        assert after_days(0) == 0  # a first day has no streak bonus
        assert after_days(1) == 2  # streak of two
        assert after_days(4) == 5
        assert after_days(20) == 10  # capped

    def test_a_day_pays_once_however_often_it_is_reopened(self):
        first = apply_warmup(Progress(), results(6), TODAY)
        again = apply_warmup(first.progress, results(6), TODAY)
        assert again.already_done
        assert again.xp == 0
        assert again.progress == first.progress

    def test_no_answers_changes_nothing(self):
        outcome = apply_warmup(Progress(), [], TODAY)
        assert outcome.already_done
        assert outcome.progress == Progress()

    def test_it_updates_review_scores_and_extends_the_daily_streak(self):
        outcome = apply_warmup(Progress(), [Result(choice("w", "mase"), True)], TODAY)
        assert outcome.progress.mastery["mase"].strength == 0.3
        assert outcome.progress.streak.count == 1

    def test_the_input_progress_is_unchanged(self):
        before = Progress()
        apply_warmup(before, results(6), TODAY)
        assert before == Progress()


class TestLedger:
    @staticmethod
    def passed_on(*days: int) -> dict[date, WarmupRecord]:
        return {date(2026, 11, d): WarmupRecord(5, 6, True) for d in days}

    def test_the_streak_counts_consecutive_passed_days_ending_today(self):
        assert warmup_streak(self.passed_on(20, 21, 22), TODAY) == 3

    def test_it_stays_alive_until_today_is_done(self):
        assert warmup_streak(self.passed_on(20, 21), TODAY) == 2

    def test_a_missed_day_breaks_it(self):
        assert warmup_streak(self.passed_on(19, 21, 22), TODAY) == 2
        assert warmup_streak(self.passed_on(19, 20), TODAY) == 0

    def test_a_failed_warmup_today_ends_it(self):
        ledger = {**self.passed_on(20, 21), TODAY: WarmupRecord(1, 6, False)}
        assert warmup_streak(ledger, TODAY) == 0

    def test_only_the_newest_days_are_kept(self):
        first = date(2024, 1, 1).toordinal()
        ledger = {
            date.fromordinal(first + n): WarmupRecord(4, 6, True) for n in range(WARMUP_LEDGER_DAYS + 20)
        }
        pruned = prune_warmups(ledger)
        assert len(pruned) == WARMUP_LEDGER_DAYS
        assert max(ledger) in pruned
        assert min(ledger) not in pruned
