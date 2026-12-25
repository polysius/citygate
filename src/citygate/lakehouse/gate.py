"""The quality gate for one source: pure checks over counts the silver step measured.

Ported from lakehouse-pipeline's quality/gate.py, with DuckDB counts in place of Great Expectations.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from citygate.lakehouse import thresholds
from citygate.lakehouse.rules import SourceRules


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class BatchStats:
    """What the silver step measured on one load, before any row was dropped."""

    rows: int
    rejects: int
    null_counts: Mapping[str, int]  # required column -> rows where it is empty or not of its type
    periods: tuple = ()  # distinct values of the rules' period column in the rows that reach silver


def _row_count_check(rows: int, history: list[int]) -> CheckResult:
    if rows == 0:
        return CheckResult("row_count", False, "the file has no rows")
    row_range = thresholds.expected_row_range(history)
    if row_range is None:
        return CheckResult("row_count", True, f"{rows:,} rows, no earlier load to compare with")
    low, high = row_range
    return CheckResult("row_count", low <= rows <= high, f"{rows:,} rows, expected {low:,} to {high:,}")


def _reject_rate_check(stats: BatchStats, limit: float) -> CheckResult:
    rate = stats.rejects / stats.rows if stats.rows else 0.0
    detail = f"{stats.rejects:,} of {stats.rows:,} rows rejected ({rate:.1%}), limit {limit:.1%}"
    return CheckResult("reject_rate", rate <= limit, detail)


def _required_nulls_check(stats: BatchStats, required: Iterable[str]) -> CheckResult:
    limit = thresholds.MAX_NULL_RATE
    worst = {
        column: stats.null_counts.get(column, 0) / stats.rows
        for column in required
        if stats.rows and stats.null_counts.get(column, 0) / stats.rows > limit
    }
    if not worst:
        return CheckResult("required_nulls", True, f"no required column is empty in more than {limit:.1%} of rows")
    listed = ", ".join(f"{column} {rate:.1%}" for column, rate in worst.items())
    return CheckResult("required_nulls", False, f"required columns empty or invalid: {listed}")


def evaluate_batch(stats: BatchStats, rules: SourceRules, history: list[int]) -> tuple[CheckResult, ...]:
    """Every check on one load. ``history`` holds the row counts of recent loads that passed, newest first."""
    checks = [_row_count_check(stats.rows, history)]
    if rules.frequency is not None:
        problem = thresholds.coverage_problem(stats.periods, rules.frequency)
        checks.append(CheckResult("coverage", problem is None, problem or f"no gaps in {rules.frequency} periods"))
    checks.append(_reject_rate_check(stats, rules.max_reject_rate))
    checks.append(_required_nulls_check(stats, rules.required))
    return tuple(checks)
