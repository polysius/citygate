"""Quality limits and the checks that need no warehouse. Plain Python, easy to test.

Ported from lakehouse-pipeline's quality/thresholds.py. The taxi pipeline gated one month of
trips; here a source is a whole file, so coverage asks for no gaps between the first and last
period instead of "reaches both ends of the month".
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import date
from enum import StrEnum
from statistics import median

# A source's row count may differ from the median of recent passed loads by this fraction.
VOLUME_TOLERANCE = 0.35
HISTORY_BATCHES = 6
# A small source (a dozen assets) needs room to grow by a few rows, so the range is never narrower than this.
MIN_SLACK_ROWS = 5

# Rejected rows are expected in raw data. A source fails when more than this share is rejected.
MAX_REJECT_RATE = 0.05
# A required column may be empty or unparseable in at most this share of rows.
MAX_NULL_RATE = 0.01

MISSING_PERIODS_SHOWN = 3


class Frequency(StrEnum):
    DAILY = "daily"
    MONTHLY = "monthly"
    YEARLY = "yearly"


def expected_row_range(history: list[int]) -> tuple[int, int] | None:
    """Row counts a new load may have, from recent loads that passed (newest first). None without history."""
    if not history:
        return None
    centre = median(history[:HISTORY_BATCHES])
    slack = max(centre * VOLUME_TOLERANCE, MIN_SLACK_ROWS)
    return int(centre - slack), int(centre + slack)


def _ordinal(period: date | int, frequency: Frequency) -> int:
    if frequency is Frequency.YEARLY:
        return int(period)
    if frequency is Frequency.MONTHLY:
        return period.year * 12 + period.month - 1  # type: ignore[union-attr]
    return period.toordinal()  # type: ignore[union-attr]


def _label(ordinal: int, frequency: Frequency) -> str:
    if frequency is Frequency.YEARLY:
        return str(ordinal)
    if frequency is Frequency.MONTHLY:
        return f"{ordinal // 12}-{ordinal % 12 + 1:02d}"
    return date.fromordinal(ordinal).isoformat()


def coverage_problem(periods: Iterable[date | int], frequency: Frequency) -> str | None:
    """Describe the periods missing between the first and last one present, or None when there are none.

    A time series with a hole in it silently skews every average and forecast built on it, so a
    hole fails the source. Periods before the first and after the last are not knowable.
    """
    present = {_ordinal(p, frequency) for p in periods}
    if not present:
        return "no periods are present"
    first, last = min(present), max(present)
    missing = [o for o in range(first, last + 1) if o not in present]
    if not missing:
        return None
    shown = ", ".join(_label(o, frequency) for o in missing[:MISSING_PERIODS_SHOWN])
    more = "" if len(missing) <= MISSING_PERIODS_SHOWN else ", ..."
    return (
        f"{len(missing)} {frequency.value} periods missing between {_label(first, frequency)}"
        f" and {_label(last, frequency)}: {shown}{more}"
    )
