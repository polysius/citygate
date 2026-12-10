from __future__ import annotations

import itertools

import pytest

from citygate.academy.curriculum import FillExercise, MatchExercise, OrderExercise
from citygate.academy.grading import (
    ChoiceAnswer,
    FillAnswer,
    MatchAnswer,
    OrderAnswer,
    SqlAnswer,
    describe_answer,
    grade_fill,
    grade_match,
    grade_order,
    is_correct,
)
from citygate.academy.random import hash_string, seeded_random, shuffled, shuffled_different
from citygate.academy.session import (
    current_exercise,
    is_finished,
    progress_fraction,
    retries_left,
    start_session,
    submit,
)
from tests.academy.fakes import choice

BASE = {"id": "x1", "prompt": "p", "explain": "e", "concepts": ("x",)}


class TestRandom:
    def test_the_generator_repeats_for_a_seed_and_stays_in_range(self):
        first, again = seeded_random(7), seeded_random(7)
        assert [first() for _ in range(5)] == [again() for _ in range(5)]
        draw = seeded_random(7)
        values = [draw() for _ in range(1000)]
        assert all(0 <= v < 1 for v in values)
        assert 0.45 < sum(values) / len(values) < 0.55

    def test_known_values_match_the_reference_algorithm(self):
        # mulberry32 with seed 1. The values were produced by running the JavaScript reference with Node.
        draw = seeded_random(1)
        assert [round(draw(), 10) for _ in range(3)] == [0.6270739406, 0.0027357212, 0.52744704]

    def test_the_string_hash_is_stable_across_processes(self):
        assert hash_string("") == 2166136261
        assert hash_string("a") == 3826002220  # FNV-1a, checked against the JavaScript reference

    def test_shuffles_keep_the_items(self):
        assert sorted(shuffled(range(10), seeded_random(3))) == list(range(10))

    @pytest.mark.parametrize("seed", range(50))
    def test_shuffled_different_never_returns_the_solved_order(self, seed):
        items = ["a", "b", "c"]
        assert shuffled_different(items, seeded_random(seed)) != items


class TestGrading:
    def test_fill_ignores_extra_whitespace_and_rejects_empty(self):
        exercise = FillExercise(type="fill", code="___", accepted=("seasonal naive", "naive"), **BASE)
        assert grade_fill(exercise, "  seasonal   naive ")
        assert not grade_fill(exercise, "seasonal")
        assert not grade_fill(exercise, "   ")

    def test_fill_ignores_case(self):
        exercise = FillExercise(type="fill", code="___", accepted=("gold",), **BASE)
        assert grade_fill(exercise, "Gold")
        assert grade_fill(exercise, "GOLD")

    def test_a_repeated_pair_cannot_stand_in_for_the_others(self):
        exercise = MatchExercise(type="match", pairs=(("1", "a"), ("2", "b"), ("3", "c")), **BASE)
        assert not grade_match(exercise, [("1", "a"), ("1", "a"), ("1", "a")])
        assert not grade_match(exercise, [("1", "a"), ("1", "a"), ("2", "b")])

    def test_order_needs_the_exact_sequence(self):
        exercise = OrderExercise(type="order", lines=("a", "b", "c"), **BASE)
        assert grade_order(exercise, ["a", "b", "c"])
        assert not grade_order(exercise, ["b", "a", "c"])
        assert not grade_order(exercise, ["a", "b"])

    def test_match_is_graded_by_pair_not_by_position(self):
        exercise = MatchExercise(type="match", pairs=(("1", "a"), ("2", "b"), ("3", "c")), **BASE)
        assert grade_match(exercise, [("3", "c"), ("1", "a"), ("2", "b")])
        assert not grade_match(exercise, [("1", "b"), ("2", "a"), ("3", "c")])
        assert not grade_match(exercise, [("1", "a")])

    def test_choice_is_checked_by_index_and_a_mismatched_answer_kind_is_wrong(self):
        assert is_correct(choice("c1"), ChoiceAnswer(0))
        assert not is_correct(choice("c1"), ChoiceAnswer(1))
        assert not is_correct(choice("c1"), FillAnswer("a"))
        assert not is_correct(choice("c1"), OrderAnswer(("a",)))
        assert not is_correct(choice("c1"), MatchAnswer((("a", "b"),)))

    def test_describe_answer_shows_the_right_answer_as_text(self):
        assert describe_answer(choice("c1")) == "a"
        assert describe_answer(OrderExercise(type="order", lines=("x", "y"), **BASE)) == "x\ny"
        assert describe_answer(MatchExercise(type="match", pairs=(("1", "a"), ("2", "b")), **BASE)) == "1 = a\n2 = b"

    def test_a_sql_answer_needs_a_warehouse(self):
        from citygate.academy.curriculum import SqlExercise

        exercise = SqlExercise(type="sql", gold_sql="SELECT 1", **BASE)
        with pytest.raises(ValueError, match="warehouse"):
            is_correct(exercise, SqlAnswer("SELECT 1"))


class TestSession:
    def test_a_missed_exercise_returns_once_and_counts_one_mistake(self):
        session = start_session([choice("1"), choice("2")])
        session = submit(session, False)  # miss 1
        assert session.mistakes == 1
        session = submit(session, True)  # 2
        assert current_exercise(session).id == "1"  # the retry comes back at the end
        session = submit(session, False)  # miss the retry again
        assert session.mistakes == 1  # a retry is not a new mistake
        assert is_finished(session)
        assert [r.correct for r in session.results] == [False, True]

    def test_submitting_after_the_end_changes_nothing(self):
        session = submit(start_session([choice("1")]), True)
        assert submit(session, False) is session


class TestProgressBar:
    @staticmethod
    def run(answers: list[bool], length: int = 4):
        session = start_session([choice(f"q{i}") for i in range(length)])
        fractions = [progress_fraction(session)]
        retries = [retries_left(session, length)]
        for correct in answers:
            session = submit(session, correct)
            fractions.append(progress_fraction(session))
            retries.append(retries_left(session, length))
        return session, fractions, retries

    def test_it_is_full_only_when_the_lesson_is_finished_even_with_retries(self):
        session, fractions, _ = self.run([False, True, False, True, True, True])
        assert is_finished(session)
        assert fractions[4] < 1  # the first pass is over but two retries remain
        assert fractions[6] == 1
        assert all(f < 1 for f in fractions[:6])

    def test_it_never_moves_backwards(self):
        _, fractions, _ = self.run([False, False, False, False, True, True, True, True])
        assert all(later >= earlier for earlier, later in itertools.pairwise(fractions))

    def test_a_perfect_lesson_has_no_retries(self):
        session, fractions, _ = self.run([True, True, True, True])
        assert is_finished(session)
        assert fractions == [0, 0.25, 0.5, 0.75, 1]

    def test_retries_are_counted_only_once_the_first_pass_is_over(self):
        _, _, retries = self.run([False, True, False, True, True, True])
        assert retries == [0, 0, 0, 0, 2, 1, 0]
