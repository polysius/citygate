"""What the learner has done so far, and the one reducer that applies a finished session to it.

Progress is immutable. ``apply_finished_session`` returns a new Progress and leaves its input alone,
so a failed save or a replayed session can never leave a half-updated record behind.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

from citygate.academy.curriculum import (
    Lesson,
    LiveExercise,
    PlayableExercise,
    Section,
    all_lessons,
)
from citygate.academy.dates import parse_day
from citygate.academy.mastery import ConceptRecord, Mastery, due_concepts, record_answer
from citygate.academy.random import hash_string, seeded_random, shuffled
from citygate.academy.session import Result
from citygate.academy.streak import MAX_FREEZES, Streak, record_lesson_done
from citygate.academy.warmup_ledger import (
    WarmupLedger,
    WarmupRecord,
    passes,
    prune_warmups,
)
from citygate.academy.xp import DEFAULT_DAILY_GOAL, SessionKind, session_xp

PROGRESS_VERSION = 1
CHECKPOINT_MAX_MISTAKES = 3  # first-try misses a learner may have in a checkpoint and still pass
CHECKPOINT_SIZE = 10
PRACTICE_SIZE = 8


@dataclass(frozen=True)
class LessonRecord:
    completions: int
    best_mistakes: int


@dataclass(frozen=True)
class Progress:
    xp: int = 0
    daily_goal: int = DEFAULT_DAILY_GOAL
    lessons: dict[str, LessonRecord] = field(default_factory=dict)
    passed_checkpoints: tuple[str, ...] = ()
    streak: Streak = field(default_factory=Streak)
    mastery: Mastery = field(default_factory=dict)
    xp_by_day: dict[date, int] = field(default_factory=dict)
    warmups: WarmupLedger = field(default_factory=dict)


def fixed_exercises(lesson: Lesson) -> list[PlayableExercise]:
    """The exercises of a lesson that do not depend on a run. Practice, warm-ups and checkpoints use only these."""
    return [e for e in lesson.exercises if not isinstance(e, LiveExercise)]


# --- unlocking ------------------------------------------------------------------------------------


def is_lesson_done(progress: Progress, lesson_id: str) -> bool:
    record = progress.lessons.get(lesson_id)
    return record is not None and record.completions > 0


def is_section_complete(progress: Progress, section: Section) -> bool:
    return all(is_lesson_done(progress, lesson.id) for lesson in all_lessons(section))


def is_section_unlocked(progress: Progress, sections: list[Section], index: int) -> bool:
    return index == 0 or sections[index - 1].id in progress.passed_checkpoints


def is_lesson_unlocked(progress: Progress, sections: list[Section], section_index: int, lesson_id: str) -> bool:
    """Lessons unlock one after another inside a section."""
    if not is_section_unlocked(progress, sections, section_index):
        return False
    lessons = all_lessons(sections[section_index])
    ids = [lesson.id for lesson in lessons]
    if lesson_id not in ids:
        return False
    at = ids.index(lesson_id)
    return at == 0 or is_lesson_done(progress, ids[at - 1])


def is_checkpoint_available(progress: Progress, sections: list[Section], index: int) -> bool:
    section = sections[index]
    return (
        is_section_unlocked(progress, sections, index)
        and is_section_complete(progress, section)
        and section.id not in progress.passed_checkpoints
    )


def next_lesson(progress: Progress, sections: list[Section]) -> tuple[int, Lesson] | None:
    """The next lesson to do, or None when only checkpoints (or nothing) remain."""
    for index, section in enumerate(sections):
        if not is_section_unlocked(progress, sections, index):
            return None
        pending = next((lesson for lesson in all_lessons(section) if not is_lesson_done(progress, lesson.id)), None)
        if pending is not None:
            return index, pending
        if section.id not in progress.passed_checkpoints:
            return None
    return None


def next_checkpoint(progress: Progress, sections: list[Section]) -> Section | None:
    for index, section in enumerate(sections):
        if is_checkpoint_available(progress, sections, index):
            return section
    return None


# --- question pools -------------------------------------------------------------------------------


def checkpoint_exercises(section: Section) -> list[PlayableExercise]:
    """Checkpoint questions spread over the units; the same set every time for one section."""
    random = seeded_random(hash_string(section.id))
    per_unit = [
        shuffled([e for lesson in unit.lessons for e in fixed_exercises(lesson)], random) for unit in section.units
    ]
    picked: list[PlayableExercise] = []
    for round_number in range(max(len(pool) for pool in per_unit)):
        for pool in per_unit:
            if round_number < len(pool) and len(picked) < CHECKPOINT_SIZE:
                picked.append(pool[round_number])
    return picked


def done_exercises(progress: Progress, sections: list[Section]) -> list[tuple[str, PlayableExercise]]:
    """(lesson id, exercise) for every fixed exercise of a finished lesson."""
    return [
        (lesson.id, exercise)
        for section in sections
        for lesson in all_lessons(section)
        if is_lesson_done(progress, lesson.id)
        for exercise in fixed_exercises(lesson)
    ]


def practicable_due_concepts(progress: Progress, sections: list[Section], today: date) -> list[str]:
    """Due concepts that at least one finished lesson can still practise, weakest first."""
    available = {c for _, exercise in done_exercises(progress, sections) for c in exercise.concepts}
    return [c for c in due_concepts(progress.mastery, today) if c in available]


def practice_exercises(progress: Progress, sections: list[Section], today: date, seed: int) -> list[PlayableExercise]:
    """Exercises from finished lessons that cover the weakest due concepts."""
    due = due_concepts(progress.mastery, today)
    rank = {concept: i for i, concept in enumerate(due)}
    candidates = []
    for _, exercise in done_exercises(progress, sections):
        ranks = [rank[c] for c in exercise.concepts if c in rank]
        if ranks:
            candidates.append((min(ranks), exercise))
    candidates.sort(key=lambda pair: pair[0])  # stable: ties keep course order
    pool = [exercise for _, exercise in candidates[: PRACTICE_SIZE * 2]]
    return shuffled(pool, seeded_random(seed))[:PRACTICE_SIZE]


# --- the reducer ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class FinishedSession:
    kind: SessionKind
    target_id: str | None  # a lesson id, or a section id for a checkpoint; None for practice
    mistakes: int
    results: tuple[Result, ...]


@dataclass(frozen=True)
class SessionOutcome:
    progress: Progress
    xp: int
    passed: bool


def apply_finished_session(progress: Progress, finished: FinishedSession, today: date) -> SessionOutcome:
    """XP, streak, lesson records, review scores and checkpoints for one finished session."""
    # Review scores update even when a checkpoint fails, so the missed concepts come back in practice.
    mastery = progress.mastery
    for result in finished.results:
        mastery = record_answer(mastery, result.exercise.concepts, result.correct, today)

    passed = finished.kind is not SessionKind.CHECKPOINT or finished.mistakes <= CHECKPOINT_MAX_MISTAKES
    if not passed:
        return SessionOutcome(replace(progress, mastery=mastery), xp=0, passed=False)

    # Replaying a passed checkpoint pays nothing, so it cannot be farmed.
    replayed = finished.kind is SessionKind.CHECKPOINT and finished.target_id in progress.passed_checkpoints
    xp = 0 if replayed else session_xp(finished.kind, finished.mistakes)

    lessons = progress.lessons
    if finished.kind is SessionKind.LESSON and finished.target_id is not None:
        old = lessons.get(finished.target_id)
        lessons = {
            **lessons,
            finished.target_id: LessonRecord(
                completions=(old.completions if old else 0) + 1,
                best_mistakes=min(old.best_mistakes, finished.mistakes) if old else finished.mistakes,
            ),
        }

    checkpoints = progress.passed_checkpoints
    if finished.kind is SessionKind.CHECKPOINT and finished.target_id and not replayed:
        checkpoints = (*checkpoints, finished.target_id)

    updated = replace(
        progress,
        xp=progress.xp + xp,
        xp_by_day={**progress.xp_by_day, today: progress.xp_by_day.get(today, 0) + xp},
        streak=record_lesson_done(progress.streak, today),
        mastery=mastery,
        lessons=lessons,
        passed_checkpoints=checkpoints,
    )
    return SessionOutcome(updated, xp=xp, passed=True)


# --- reading a save -------------------------------------------------------------------------------


def progress_to_json(progress: Progress) -> dict[str, Any]:
    return {
        "version": PROGRESS_VERSION,
        "xp": progress.xp,
        "daily_goal": progress.daily_goal,
        "lessons": {
            lesson_id: {"completions": r.completions, "best_mistakes": r.best_mistakes}
            for lesson_id, r in progress.lessons.items()
        },
        "passed_checkpoints": list(progress.passed_checkpoints),
        "streak": {
            "count": progress.streak.count,
            "last_day": progress.streak.last_day.isoformat() if progress.streak.last_day else None,
            "freezes": progress.streak.freezes,
        },
        "mastery": {
            concept: {"strength": r.strength, "last_day": r.last_day.isoformat(), "seen": r.seen, "correct": r.correct}
            for concept, r in progress.mastery.items()
        },
        "xp_by_day": {day.isoformat(): xp for day, xp in progress.xp_by_day.items()},
        "warmups": {
            day.isoformat(): {"correct": r.correct, "total": r.total, "passed": r.passed}
            for day, r in progress.warmups.items()
        },
    }


def _mapping(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _number(value: object, fallback: float, low: float, high: float) -> float:
    """A finite number inside [low, high], or the fallback. Booleans are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return fallback
    # An int is always finite, and a huge one cannot be passed to isfinite, so only floats are checked for that.
    if isinstance(value, float) and not math.isfinite(value):
        return fallback
    return value if low <= value <= high else fallback


def _count(value: object, fallback: int, high: int = 10**9) -> int:
    return math.floor(_number(value, fallback, 0, high))


def _clamp_to_today(day: date, today: date) -> date:
    """A day in the future (a clock set ahead once, or a hand-edited file) counts as today."""
    return min(day, today)


def sanitize_progress(saved: object, today: date) -> Progress:
    """Turn whatever was read from disk into a Progress the rest of the code can trust.

    A bad field falls back to its default instead of crashing on every launch.
    """
    root = _mapping(saved)
    if root.get("version") != PROGRESS_VERSION:
        return Progress()

    lessons = {}
    for lesson_id, value in _mapping(root.get("lessons")).items():
        record = _mapping(value)
        if record:
            lessons[lesson_id] = LessonRecord(
                completions=_count(record.get("completions"), 1, 10**6),
                best_mistakes=_count(record.get("best_mistakes"), 0, 10**6),
            )

    mastery: Mastery = {}
    for concept, value in _mapping(root.get("mastery")).items():
        record = _mapping(value)
        last_day = parse_day(record.get("last_day"))
        if last_day is not None:
            mastery[concept] = ConceptRecord(
                strength=float(_number(record.get("strength"), 0, 0, 1)),
                last_day=_clamp_to_today(last_day, today),
                seen=_count(record.get("seen"), 0),
                correct=_count(record.get("correct"), 0),
            )

    xp_by_day = {}
    for key, value in _mapping(root.get("xp_by_day")).items():
        day = parse_day(key)
        if day is not None:
            xp_by_day[day] = _count(value, 0, 10**6)

    checkpoints = root.get("passed_checkpoints")
    return Progress(
        xp=_count(root.get("xp"), 0),
        daily_goal=_count(root.get("daily_goal"), DEFAULT_DAILY_GOAL, 10_000) or DEFAULT_DAILY_GOAL,
        lessons=lessons,
        passed_checkpoints=tuple(c for c in checkpoints if isinstance(c, str)) if isinstance(checkpoints, list) else (),
        streak=_sanitize_streak(root.get("streak"), today),
        mastery=mastery,
        xp_by_day=xp_by_day,
        warmups=_sanitize_warmups(root.get("warmups"), today),
    )


def _sanitize_streak(value: object, today: date) -> Streak:
    record = _mapping(value)
    last_day = parse_day(record.get("last_day"))
    if last_day is None:
        return Streak()
    return Streak(
        count=_count(record.get("count"), 0, 10**6),
        last_day=_clamp_to_today(last_day, today),
        freezes=_count(record.get("freezes"), 0, MAX_FREEZES),
    )


def _sanitize_warmups(value: object, today: date) -> WarmupLedger:
    ledger: WarmupLedger = {}
    for key, entry in _mapping(value).items():
        day = parse_day(key)
        record = _mapping(entry)
        # A day in the future cannot have happened; keeping it would let it push today out of the ledger.
        if day is None or day > today or not record:
            continue
        total = _count(record.get("total"), 0, 100)
        correct = min(total, _count(record.get("correct"), 0, 100))
        # "Passed" must agree with the score, so a hand-edited flag cannot invent a streak.
        ledger[day] = WarmupRecord(correct, total, passed=record.get("passed") is True and passes(correct, total))
    return prune_warmups(ledger)
