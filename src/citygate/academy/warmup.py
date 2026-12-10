"""The daily warm-up: six questions from finished lessons, weakest concepts first."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date

from citygate.academy.curriculum import PlayableExercise, Section
from citygate.academy.mastery import effective_strength, record_answer
from citygate.academy.progress import Progress, done_exercises
from citygate.academy.random import hash_string, seeded_random, shuffled
from citygate.academy.session import Result
from citygate.academy.streak import record_lesson_done
from citygate.academy.warmup_ledger import (
    PASS_XP,
    PERFECT_XP,
    STREAK_XP_CAP,
    STREAK_XP_PER_DAY,
    WARMUP_SIZE,
    XP_PER_CORRECT,
    WarmupRecord,
    passes,
    prune_warmups,
    warmup_done,
    warmup_streak,
)

UNSEEN_STRENGTH = 0.5  # a concept never answered is neither first nor last in line
PER_LESSON_CAP = 2  # so the warm-up covers several topics


def warmup_eligible(progress: Progress, sections: list[Section], today: date) -> bool:
    """Whether today's warm-up is waiting: not done yet, and a finished lesson can supply questions."""
    return not warmup_done(progress.warmups, today) and bool(warmup_exercises(progress, sections, today))


def warmup_exercises(progress: Progress, sections: list[Section], today: date) -> list[PlayableExercise]:
    """Six questions from finished lessons, the same all day and different from day to day.

    The seeded shuffle breaks ties between equally weak concepts differently each day.
    """
    pool = [
        (lesson_id, exercise, _weakest_strength(progress, exercise, today))
        for lesson_id, exercise in done_exercises(progress, sections)
    ]
    shuffled_pool = shuffled(pool, seeded_random(hash_string(f"warmup:{today.isoformat()}")))
    ordered = sorted(shuffled_pool, key=lambda item: item[2])

    picked: list[tuple[str, PlayableExercise, float]] = []
    per_lesson: dict[str, int] = {}
    for item in ordered:
        if len(picked) == WARMUP_SIZE:
            break
        if per_lesson.get(item[0], 0) >= PER_LESSON_CAP:
            continue
        per_lesson[item[0]] = per_lesson.get(item[0], 0) + 1
        picked.append(item)
    # Few finished lessons: allow more from one lesson rather than fewer questions.
    for item in ordered:
        if len(picked) == WARMUP_SIZE:
            break
        if not any(item is chosen for chosen in picked):
            picked.append(item)
    return [exercise for _, exercise, _ in picked]


def _weakest_strength(progress: Progress, exercise: PlayableExercise, today: date) -> float:
    strengths = [
        effective_strength(progress.mastery[c], today) if c in progress.mastery else UNSEEN_STRENGTH
        for c in exercise.concepts
    ]
    return min(strengths)


@dataclass(frozen=True)
class WarmupOutcome:
    progress: Progress
    already_done: bool  # the day had been dealt with already, so nothing changed
    correct: int
    total: int
    passed: bool
    perfect: bool
    streak: int  # warm-up streak in days after this warm-up
    xp_events: tuple[tuple[str, int], ...]  # (reason, amount) for every line that paid
    xp: int


def apply_warmup(progress: Progress, results: list[Result] | tuple[Result, ...], today: date) -> WarmupOutcome:
    """Apply a finished warm-up. A day pays once, however often the app or the clock changes."""
    total = len(results)
    correct = sum(1 for r in results if r.correct)
    passed = passes(correct, total)
    perfect = passed and correct == total

    if warmup_done(progress.warmups, today) or total == 0:
        return WarmupOutcome(progress, True, correct, total, passed, perfect, streak=0, xp_events=(), xp=0)

    mastery = progress.mastery
    for result in results:
        mastery = record_answer(mastery, result.exercise.concepts, result.correct, today)
    warmups = prune_warmups({**progress.warmups, today: WarmupRecord(correct, total, passed)})
    streak = warmup_streak(warmups, today)

    events: list[tuple[str, int]] = []
    if correct:
        events.append((f"{correct} correct", correct * XP_PER_CORRECT))
    if passed:
        events.append(("Warm-up passed", PASS_XP))
    if perfect:
        events.append(("Perfect warm-up", PERFECT_XP))
    if passed and streak > 1:
        events.append((f"{streak}-day warm-up streak", min(streak * STREAK_XP_PER_DAY, STREAK_XP_CAP)))
    xp = sum(amount for _, amount in events)

    updated = replace(
        progress,
        xp=progress.xp + xp,
        xp_by_day={**progress.xp_by_day, today: progress.xp_by_day.get(today, 0) + xp},
        streak=record_lesson_done(progress.streak, today),  # a warm-up counts as learning for the daily streak
        mastery=mastery,
        warmups=warmups,
    )
    return WarmupOutcome(updated, False, correct, total, passed, perfect, streak, tuple(events), xp)
