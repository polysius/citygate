"""Grading a SQL exercise: run the learner's SELECT and the gold SELECT, then compare the rows.

Both queries go through the agent's read-only guard first, so a learner cannot read files or change
data from the exercise box. Two answers are equal when they return the same rows, whatever the column
names, the column order or (unless the gold SQL sorts) the row order.
"""

from __future__ import annotations

import math
from collections import Counter
from datetime import date, datetime
from decimal import Decimal
from itertools import permutations
from typing import Any

import sqlglot
from sqlglot import expressions as exp

from citygate.academy.curriculum import SqlExercise
from citygate.agent.executor import QueryError, QueryResult, run_query
from citygate.agent.guard import UnsafeSQLError, validate_select
from citygate.core.warehouse import Warehouse

# Exercises use only gold tables built from real data, so they run on any warehouse that has the lakehouse.
GRADED_TABLES = frozenset(
    {"fct_weather_daily", "fct_gas_monthly", "fct_sendout_daily", "dim_customer_counts", "dim_asset"}
)
MAX_PERMUTED_COLUMNS = 5  # trying every column order costs n!, so wide results must match in order
FLOAT_DECIMALS = 6  # avg(x) and sum(x)/count(x) differ in the last bits


def grade_sql(exercise: SqlExercise, learner_sql: str, warehouse: Warehouse) -> bool:
    """True when the learner's rows match the gold rows. Unsafe or failing learner SQL is simply wrong."""
    gold = _run_guarded(exercise.gold_sql, warehouse)  # a broken gold query is a curriculum bug: let it raise
    if gold.truncated:
        raise ValueError(f"gold SQL of {exercise.id} returns more rows than the row cap")
    try:
        learner = _run_guarded(learner_sql, warehouse)
    except (UnsafeSQLError, QueryError):
        return False
    if learner.truncated:
        return False
    return same_rows(learner, gold, ordered=_sorts_rows(exercise.gold_sql))


def same_rows(candidate: QueryResult, gold: QueryResult, *, ordered: bool) -> bool:
    width = len(gold.columns)
    if len(candidate.columns) != width or len(candidate.rows) != len(gold.rows):
        return False
    wanted = _normalise(gold.rows)
    column_orders = [tuple(range(width))]
    if width <= MAX_PERMUTED_COLUMNS:
        column_orders = list(permutations(range(width)))
    for order in column_orders:
        rows = _normalise(candidate.rows, order)
        if (rows == wanted) if ordered else (Counter(rows) == Counter(wanted)):
            return True
    return False


def _run_guarded(sql: str, warehouse: Warehouse) -> QueryResult:
    return run_query(warehouse, validate_select(sql, set(GRADED_TABLES)).sql)


def _sorts_rows(gold_sql: str) -> bool:
    tree = sqlglot.parse_one(gold_sql, read="duckdb")
    return isinstance(tree, exp.Select) and tree.args.get("order") is not None


def _normalise(rows: tuple[tuple[Any, ...], ...], column_order: tuple[int, ...] | None = None) -> list[tuple]:
    indices = column_order if column_order is not None else range(len(rows[0]) if rows else 0)
    return [tuple(_cell(row[i]) for i in indices) for row in rows]


def _cell(value: Any) -> Any:
    """One comparable value: numbers compare as rounded floats, NaN as NULL, dates as text."""
    if hasattr(value, "item") and not isinstance(value, (date, datetime)):
        value = value.item()  # numpy scalar to plain Python
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, Decimal)):
        return round(float(value), FLOAT_DECIMALS)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    return str(value)
