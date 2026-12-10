"""The record of each day's warm-up: passed, failed or never done."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from citygate.academy.dates import shift_day

WARMUP_SIZE = 6
WARMUP_PASS_AT = 4  # right answers needed to pass, or all of them when fewer questions exist
WARMUP_LEDGER_DAYS = 800  # about two years of daily play, so the save cannot grow without bound

XP_PER_CORRECT = 2
PASS_XP = 10
PERFECT_XP = 5
STREAK_XP_PER_DAY = 1
STREAK_XP_CAP = 10


@dataclass(frozen=True)
class WarmupRecord:
    correct: int
    total: int
    passed: bool


WarmupLedger = dict[date, WarmupRecord]


def warmup_done(ledger: WarmupLedger, day: date) -> bool:
    """Whether the warm-up was already dealt with on ``day``, passed or failed."""
    return day in ledger


def warmup_streak(ledger: WarmupLedger, today: date) -> int:
    """Days in a row, ending today, on which the warm-up was passed.

    While today's warm-up is not done the streak is still alive and counts up to yesterday;
    a failed warm-up today ends it.
    """
    todays = ledger.get(today)
    if todays is not None and not todays.passed:
        return 0
    day = today if todays is not None else shift_day(today, -1)
    count = 0
    while (record := ledger.get(day)) is not None and record.passed:
        count += 1
        day = shift_day(day, -1)
    return count


def prune_warmups(ledger: WarmupLedger) -> WarmupLedger:
    """Only the newest days."""
    newest = sorted(ledger)[-WARMUP_LEDGER_DAYS:]
    return {day: ledger[day] for day in newest}


def passes(correct: int, total: int) -> bool:
    return total > 0 and correct >= min(WARMUP_PASS_AT, total)
