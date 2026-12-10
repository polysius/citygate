"""A terminal session runner with injected input and output, so a whole session can be scripted in a test.

What the learner types, by exercise type:
    choice  the number of an option, for example ``2``
    fill    the text for the blank
    order   the numbers of the shuffled lines in the right order, separated by spaces, for example ``2 3 1``
    match   each left number with a right letter, for example ``1b 2a 3c``
    sql     one SELECT statement on a single line
An answer that cannot be read counts as wrong, like any other wrong answer.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from string import ascii_lowercase

from citygate.academy.curriculum import (
    ChoiceExercise,
    FillExercise,
    Lesson,
    MatchExercise,
    OrderExercise,
    PlayableExercise,
    Section,
    SqlExercise,
    load_curriculum,
)
from citygate.academy.grading import (
    Answer,
    ChoiceAnswer,
    FillAnswer,
    MatchAnswer,
    OrderAnswer,
    SqlAnswer,
    describe_answer,
    is_correct,
)
from citygate.academy.live import resolve_live
from citygate.academy.progress import (
    FinishedSession,
    Progress,
    apply_finished_session,
    checkpoint_exercises,
    next_checkpoint,
    next_lesson,
    practicable_due_concepts,
    practice_exercises,
)
from citygate.academy.random import hash_string, seeded_random, shuffled_different
from citygate.academy.session import (
    Result,
    current_exercise,
    is_finished,
    start_session,
    submit,
)
from citygate.academy.store import load_progress, progress_path, save_progress
from citygate.academy.streak import visible_streak
from citygate.academy.warmup import apply_warmup, warmup_eligible, warmup_exercises
from citygate.academy.xp import SessionKind, level_progress
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse

Ask = Callable[[str], str]
Show = Callable[[str], None]


class PlayKind(StrEnum):
    WARMUP = "warmup"
    LESSON = "lesson"
    CHECKPOINT = "checkpoint"
    PRACTICE = "practice"
    NOTHING = "nothing"  # no warm-up due, no lesson or checkpoint left, nothing fading


@dataclass(frozen=True)
class PlayResult:
    kind: PlayKind
    target_id: str | None
    xp: int
    passed: bool
    progress: Progress


def play(
    settings: Settings,
    warehouse: Warehouse,
    ask: Ask,
    show: Show,
    today: date,
    *,
    sections: list[Section] | None = None,
) -> PlayResult:
    """Run one session and save progress.

    The order is the warm-up if it is due, then the next lesson, then a pending checkpoint, then practice.
    """
    sections = sections if sections is not None else load_curriculum()
    path = progress_path(settings)
    progress = load_progress(path, today)
    io = _Io(ask, show, warehouse, today)

    if warmup_eligible(progress, sections, today):
        result = _play_warmup(progress, sections, io)
    elif (upcoming := next_lesson(progress, sections)) is not None:
        result = _play_lesson(progress, upcoming[1], io, warehouse)
    elif (section := next_checkpoint(progress, sections)) is not None:
        result = _play_checkpoint(progress, section, io)
    elif practicable_due_concepts(progress, sections, today):
        result = _play_practice(progress, sections, io)
    else:
        show("Nothing is due. Come back tomorrow for the warm-up.")
        return PlayResult(PlayKind.NOTHING, None, 0, True, progress)

    save_progress(path, result.progress)
    _show_scoreboard(result.progress, today, show)
    return result


@dataclass(frozen=True)
class _Io:
    ask: Ask
    show: Show
    warehouse: Warehouse
    today: date


# --- the four kinds of session ------------------------------------------------------------------


def _play_warmup(progress: Progress, sections: list[Section], io: _Io) -> PlayResult:
    io.show("Daily warm-up: questions from lessons you have finished.")
    results = [Result(e, _ask_exercise(e, io)) for e in warmup_exercises(progress, sections, io.today)]
    outcome = apply_warmup(progress, results, io.today)
    io.show(f"{outcome.correct} of {outcome.total} right. " + ("Warm-up passed." if outcome.passed else "Not passed."))
    for reason, amount in outcome.xp_events:
        io.show(f"  +{amount} XP  {reason}")
    return PlayResult(PlayKind.WARMUP, None, outcome.xp, outcome.passed, outcome.progress)


def _play_lesson(progress: Progress, lesson: Lesson, io: _Io, warehouse: Warehouse) -> PlayResult:
    io.show(f"Lesson: {lesson.title}")
    for paragraph in lesson.teach:
        io.show(paragraph)
    exercises = resolve_live(lesson.exercises, warehouse)
    return _run_queue(progress, SessionKind.LESSON, lesson.id, exercises, io)


def _play_checkpoint(progress: Progress, section: Section, io: _Io) -> PlayResult:
    io.show(f"Checkpoint: {section.title}. Miss more than 3 on the first try and it does not count.")
    return _run_queue(progress, SessionKind.CHECKPOINT, section.id, checkpoint_exercises(section), io)


def _play_practice(progress: Progress, sections: list[Section], io: _Io) -> PlayResult:
    io.show("Practice: concepts that are fading.")
    seed = hash_string(f"practice:{io.today.isoformat()}")
    exercises = practice_exercises(progress, sections, io.today, seed)
    return _run_queue(progress, SessionKind.PRACTICE, None, exercises, io)


def _run_queue(
    progress: Progress, kind: SessionKind, target_id: str | None, exercises: list[PlayableExercise], io: _Io
) -> PlayResult:
    """Ask every exercise, and each missed one a second time at the end, then apply the session."""
    session = start_session(exercises)
    while not is_finished(session):
        exercise = current_exercise(session)
        assert exercise is not None
        if exercise.id in session.missed:
            io.show("Once more:")
        session = submit(session, _ask_exercise(exercise, io))

    outcome = apply_finished_session(
        progress, FinishedSession(kind, target_id, session.mistakes, session.results), io.today
    )
    if outcome.passed:
        io.show(f"Done with {session.mistakes} first-try mistakes. +{outcome.xp} XP")
    else:
        io.show(f"{session.mistakes} first-try mistakes is too many for a checkpoint. Review and try again.")
    return PlayResult(PlayKind(kind.value), target_id, outcome.xp, outcome.passed, outcome.progress)


# --- one exercise -------------------------------------------------------------------------------


def _ask_exercise(exercise: PlayableExercise, io: _Io) -> bool:
    io.show("")
    io.show(exercise.prompt)
    answer = _read_answer(exercise, io)
    correct = answer is not None and is_correct(exercise, answer, io.warehouse)
    io.show("Correct." if correct else f"Not quite. The answer:\n{describe_answer(exercise)}")
    io.show(exercise.explain)
    return correct


def _read_answer(exercise: PlayableExercise, io: _Io) -> Answer | None:
    """Show the question's options, read one line and parse it. None when the line cannot be read as an answer."""
    match exercise:
        case ChoiceExercise():
            for number, option in enumerate(exercise.options, start=1):
                io.show(f"  {number}. {option}")
            return _parse_choice(io.ask("Your choice: "), len(exercise.options))
        case FillExercise():
            io.show(exercise.code)
            return FillAnswer(io.ask("Fill the blank: "))
        case OrderExercise():
            return _read_order(exercise, io)
        case MatchExercise():
            return _read_match(exercise, io)
        case SqlExercise():
            return SqlAnswer(io.ask("SQL> "))


def _parse_choice(line: str, option_count: int) -> ChoiceAnswer | None:
    text = line.strip()
    if text.isascii() and text.isdigit() and 1 <= int(text) <= option_count:
        return ChoiceAnswer(int(text) - 1)
    return None


def _shuffle_for(exercise_id: str, items: tuple[str, ...], today: date) -> list[str]:
    """The same shuffle all day for one exercise, so a retry shows the same screen."""
    return shuffled_different(items, seeded_random(hash_string(f"{exercise_id}:{today.isoformat()}")))


def _read_order(exercise: OrderExercise, io: _Io) -> OrderAnswer | None:
    lines = _shuffle_for(exercise.id, exercise.lines, io.today)
    for number, line in enumerate(lines, start=1):
        io.show(f"  {number}. {line}")
    picked = io.ask("Put them in order (numbers separated by spaces): ").split()
    if sorted(picked) != sorted(str(n) for n in range(1, len(lines) + 1)):
        return None
    return OrderAnswer(tuple(lines[int(n) - 1] for n in picked))


def _read_match(exercise: MatchExercise, io: _Io) -> MatchAnswer | None:
    lefts = [left for left, _ in exercise.pairs]
    rights = _shuffle_for(exercise.id, tuple(right for _, right in exercise.pairs), io.today)
    for number, left in enumerate(lefts, start=1):
        io.show(f"  {number}. {left}")
    for letter, right in zip(ascii_lowercase, rights, strict=False):
        io.show(f"  {letter}. {right}")
    entries = re.findall(r"(\d+)\s*([a-z])", io.ask("Match each number to a letter (like 1b 2a): ").lower())
    pairs = []
    for number, letter in entries:
        if not (1 <= int(number) <= len(lefts) and letter in ascii_lowercase[: len(rights)]):
            return None
        pairs.append((lefts[int(number) - 1], rights[ascii_lowercase.index(letter)]))
    return MatchAnswer(tuple(pairs))


def _show_scoreboard(progress: Progress, today: date, show: Show) -> None:
    levels = level_progress(progress.xp)
    today_xp = progress.xp_by_day.get(today, 0)
    show("")
    show(
        f"Level {levels.level} ({levels.into}/{levels.span} XP to the next). "
        f"Streak {visible_streak(progress.streak, today)} days. "
        f"Today {today_xp}/{progress.daily_goal} XP."
    )


__all__ = ["PlayKind", "PlayResult", "play"]
