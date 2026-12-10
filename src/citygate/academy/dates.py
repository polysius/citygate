"""Streaks count the learner's local calendar days, so a day is a plain ``date``, never a timestamp."""

from __future__ import annotations

from datetime import date, timedelta


def days_between(start: date, end: date) -> int:
    """Whole calendar days from ``start`` to ``end`` (negative when ``end`` is earlier)."""
    return (end - start).days


def shift_day(day: date, delta: int) -> date:
    return day + timedelta(days=delta)


def parse_day(value: object) -> date | None:
    """A real calendar day from an ISO string such as ``2026-11-22``; None for anything else."""
    if not isinstance(value, str) or len(value) != 10:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None
