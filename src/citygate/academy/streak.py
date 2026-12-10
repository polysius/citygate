"""The daily streak: one lesson a day, with freezes that cover missed days."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from citygate.academy.dates import days_between

MAX_FREEZES = 2
FREEZE_EVERY = 7  # a freeze is earned each time the streak reaches a multiple of this


@dataclass(frozen=True)
class Streak:
    count: int = 0
    last_day: date | None = None  # the day of the last finished session, None before the first
    freezes: int = 0


def visible_streak(streak: Streak, today: date) -> int:
    """The streak a learner sees today: each missed day needs one freeze, or the streak reads 0."""
    if streak.last_day is None:
        return 0
    missed_days = days_between(streak.last_day, today) - 1
    if missed_days <= 0:
        return streak.count
    return streak.count if streak.freezes >= missed_days else 0


def record_lesson_done(streak: Streak, today: date) -> Streak:
    # Same day, or the clock moved backwards (travel, a corrected clock): no new streak day.
    if streak.last_day is not None and days_between(streak.last_day, today) <= 0:
        return streak
    if streak.last_day is None:
        return Streak(1, today, streak.freezes)

    missed_days = days_between(streak.last_day, today) - 1
    if missed_days > streak.freezes:
        return Streak(1, today, streak.freezes)

    count = streak.count + 1
    earned = 1 if count % FREEZE_EVERY == 0 else 0
    freezes = min(MAX_FREEZES, streak.freezes - max(missed_days, 0) + earned)
    return Streak(count, today, freezes)
