"""Rule-based failure taxonomy for benchmark questions that were answered incorrectly.

The rules are heuristics over the predicted and gold SQL. They give counts that are good enough to
track change between runs, not a diagnosis of any one query.
"""

from __future__ import annotations

import sqlglot
from sqlglot import expressions as exp

from citygate.agent.answer import Status

CLASSES = ["declined", "wrong_join", "wrong_filter", "hallucinated_column", "aggregation_error", "other"]

# Fragments of DuckDB's binder and catalogue errors, and of the guard's, that mean a name was invented.
_UNKNOWN_NAME = ("does not exist", "does not have a column", "not found in FROM clause", "not in the allowed set")


def classify_failure(status: str, error: str, predicted_sql: str, gold_sql: str) -> str:
    if status == Status.DECLINED:
        return "declined"
    if error and any(fragment in error for fragment in _UNKNOWN_NAME):
        return "hallucinated_column"
    if not predicted_sql:
        return "other"
    try:
        predicted = sqlglot.parse_one(predicted_sql, read="duckdb")
        gold = sqlglot.parse_one(gold_sql, read="duckdb")
    except sqlglot.errors.SqlglotError:
        return "other"

    if _tables(predicted) != _tables(gold):
        return "wrong_join"
    if _shape(predicted) != _shape(gold):
        return "aggregation_error"
    if _filters(predicted) != _filters(gold):
        return "wrong_filter"
    return "other"


def _tables(tree: exp.Expression) -> set[str]:
    ctes = {cte.alias_or_name for cte in tree.find_all(exp.CTE)}
    return {t.name for t in tree.find_all(exp.Table) if t.name not in ctes}


def _shape(tree: exp.Expression) -> tuple:
    """Which aggregation features the query uses: functions, grouping, filtering of groups and limits."""
    return (
        tuple(sorted({type(f).__name__ for f in tree.find_all(exp.AggFunc)})),
        tree.find(exp.Group) is not None,
        tree.find(exp.Having) is not None,
        tree.find(exp.Limit) is not None,
    )


def _filters(tree: exp.Expression) -> set[str]:
    """WHERE conditions as text, with table aliases removed so `r.year` equals `year`."""
    where = tree.find(exp.Where)
    if where is None:
        return set()
    condition = where.this.copy()
    for column in condition.find_all(exp.Column):
        column.set("table", None)
    parts = condition.flatten() if isinstance(condition, exp.And) else [condition]
    return {part.sql(dialect="duckdb").lower() for part in parts}
