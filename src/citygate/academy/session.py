"""One run through a list of exercises. A wrong answer sends that exercise to the back of the queue once more."""

from __future__ import annotations

from dataclasses import dataclass, replace

from citygate.academy.curriculum import PlayableExercise


@dataclass(frozen=True)
class Result:
    exercise: PlayableExercise
    correct: bool  # first try


@dataclass(frozen=True)
class Session:
    queue: tuple[PlayableExercise, ...]
    position: int = 0
    mistakes: int = 0  # first-try wrong answers, which set the XP
    missed: tuple[str, ...] = ()  # ids already answered wrong, so a retry is not a new mistake
    results: tuple[Result, ...] = ()


def start_session(exercises: list[PlayableExercise] | tuple[PlayableExercise, ...]) -> Session:
    return Session(queue=tuple(exercises))


def current_exercise(session: Session) -> PlayableExercise | None:
    return session.queue[session.position] if session.position < len(session.queue) else None


def is_finished(session: Session) -> bool:
    return session.position >= len(session.queue)


def submit(session: Session, correct: bool) -> Session:
    exercise = current_exercise(session)
    if exercise is None:
        return session

    is_retry = exercise.id in session.missed
    results = session.results if is_retry else (*session.results, Result(exercise, correct))
    advanced = replace(session, position=session.position + 1, results=results)
    if correct or is_retry:
        return advanced
    return replace(
        advanced,
        queue=(*session.queue, exercise),
        mistakes=session.mistakes + 1,
        missed=(*session.missed, exercise.id),
    )


def progress_fraction(session: Session) -> float:
    """0 to 1 through the whole queue, retries included. It reaches 1 only when the session is finished."""
    return min(1.0, session.position / len(session.queue)) if session.queue else 0.0


def retries_left(session: Session, original_length: int) -> int:
    """Questions still to answer in the retry round, or 0 while the first pass is running."""
    if session.position < original_length:
        return 0
    return max(0, len(session.queue) - session.position)
