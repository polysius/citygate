"""Static SQL safety check: one read-only SELECT over allowlisted tables and functions.

DuckDB can read files and URLs straight from SQL (``read_csv``, ``FROM 'x.csv'``), attach other
databases and change settings, so this guard is the barrier that matters. The executor adds a row cap,
a timeout and a rolled-back transaction, but none of those stop a file read. The guard therefore
rejects by allowlist: a function or table that is not named here does not run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import sqlglot
from sqlglot import expressions as exp
from sqlglot.errors import SqlglotError

DIALECT = "duckdb"

# sqlglot gives common functions (Sum, Avg, Round, TimeToStr...) their own node type. A function it
# cannot name is "anonymous", and DuckDB's file readers and catalogue functions (glob, getenv, query,
# duckdb_settings...) are all anonymous, so an anonymous function runs only if it is listed here.
ALLOWED_ANONYMOUS_FUNCTIONS = frozenset([
    "abs", "acos", "any_value", "anyvalue", "approx_count_distinct", "approxdistinct", "arg_max",
    "arg_min", "array_agg", "asin", "atan", "atan2", "avg", "bool_and", "bool_or", "cast", "cbrt",
    "ceil", "ceiling", "coalesce", "concat", "concat_ws", "contains", "corr", "cos", "count",
    "count_if", "countif", "covar_pop", "covar_samp", "date_diff", "date_part", "date_trunc",
    "datediff", "datepart", "datetrunc", "day", "dayname", "dayofmonth", "dayofweek", "dayofyear",
    "degrees", "ends_with", "epoch", "exp", "extract", "first", "floor", "format", "greatest", "if",
    "ifnull", "ilike", "in", "last", "least", "left", "length", "list", "ln", "log", "log10", "log2",
    "lower", "lpad", "ltrim", "make_date", "max", "max_by", "median", "min", "min_by", "mod", "mode",
    "month", "monthname", "not", "nullif", "percentile_cont", "percentile_disc", "pi", "pow", "power",
    "printf", "quantile", "quantile_cont", "quantile_disc", "quarter", "radians", "regexp_extract",
    "regexp_matches", "regexp_replace", "replace", "right", "round", "row_number", "rank", "dense_rank",
    "lag", "lead", "ntile", "first_value", "last_value", "nth_value", "cume_dist", "percent_rank",
    "rpad", "rtrim", "sign", "sin", "split_part", "sqrt", "starts_with", "stddev", "stddev_pop",
    "stddev_samp", "str_split", "strftime", "strlen", "string_agg", "strptime", "substr", "substring",
    "sum", "tan", "trim", "trunc", "try_cast", "upper", "var_pop", "var_samp", "variance", "week",
    "weekofyear", "year", "regr_slope", "regr_intercept", "regr_r2", "regr_count", "regr_avgx",
    "regr_avgy", "list_aggregate", "group_concat", "isnan", "isinf", "isfinite", "typeof", "now",
    "today",
])

# sqlglot also types some dangerous functions (ReadCSV, ReadParquet, GenerateSeries...). A typed node
# whose class name matches this pattern is rejected, as a second check beside the anonymous allowlist.
_RISKY_TYPED_FUNCTION = re.compile(
    r"read|scan|load|file|env|setting|sleep|query|http|url|system|version|catalog|database|schema|"
    r"session|user|series|explode|unnest|generate|sniff|open|xml|json|table|uuid|rand|current(?!date|time)",
    re.IGNORECASE,
)

# Node types that are never part of a read-only SELECT, wherever they appear in the tree.
FORBIDDEN_NODE_NAMES = (
    "Insert", "Update", "Delete", "Drop", "Create", "Alter", "Command", "Merge", "Set", "Copy", "Into",
    "TruncateTable", "Grant", "Lock", "Attach", "Detach", "Install", "Pragma", "Describe", "Summarize",
    "Use", "Export", "Analyze", "Transaction", "Commit", "Rollback", "LoadData", "Show", "Declare",
)
FORBIDDEN_NODES = tuple(getattr(exp, name) for name in FORBIDDEN_NODE_NAMES if hasattr(exp, name))

# A table or WITH name must look like an ordinary identifier, so a quoted path or a name with a dot
# cannot stand in for a file.
_PLAIN_NAME = re.compile(r"^[a-z_][a-z0-9_]*$")


class UnsafeSQLError(ValueError):
    """Raised when a query is not allowed to reach the database."""


@dataclass(frozen=True)
class GuardResult:
    sql: str
    tables: frozenset[str]


def validate_select(sql: str, allowed_tables: set[str] | frozenset[str]) -> GuardResult:
    """Return the cleaned SQL if it is a single read-only SELECT over allowed tables."""
    try:
        statements = sqlglot.parse(sql, read=DIALECT)
    except SqlglotError as error:  # includes ParseError and TokenError
        raise UnsafeSQLError(f"SQL could not be parsed: {error}") from error

    statements = [s for s in statements if s is not None]
    if len(statements) != 1:
        raise UnsafeSQLError("Exactly one SQL statement is allowed.")
    tree = statements[0]

    if not isinstance(tree, (exp.Select, exp.SetOperation, exp.Subquery)):
        raise UnsafeSQLError(f"Only SELECT queries are allowed, got {type(tree).__name__}.")

    _reject_forbidden_nodes(tree)
    _reject_unlisted_functions(tree)
    _reject_odd_cte_names(tree)
    tables = _check_tables(tree, {name.lower() for name in allowed_tables})
    return GuardResult(sql=tree.sql(dialect=DIALECT), tables=frozenset(tables))


def _reject_forbidden_nodes(tree: exp.Expression) -> None:
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise UnsafeSQLError(f"{type(node).__name__} is not allowed inside a query.")


def _reject_unlisted_functions(tree: exp.Expression) -> None:
    for func in tree.find_all(exp.Func):
        if isinstance(func, exp.Anonymous):
            name = str(func.this).lower()
            if name not in ALLOWED_ANONYMOUS_FUNCTIONS:
                raise UnsafeSQLError(f"Function {name} is not allowed.")
        elif _RISKY_TYPED_FUNCTION.search(type(func).__name__):
            raise UnsafeSQLError(f"Function {func.sql_name().lower()} is not allowed.")


def _reject_odd_cte_names(tree: exp.Expression) -> None:
    for cte in tree.find_all(exp.CTE):
        if not _PLAIN_NAME.match(cte.alias_or_name.lower()):
            raise UnsafeSQLError(f"WITH alias {cte.alias_or_name} is not allowed.")


def _is_local_cte(table: exp.Table, name: str) -> bool:
    """True when `name` resolves to a WITH alias visible at this reference.

    A non-recursive CTE sees only the CTEs defined before it; the query body sees all of them.
    Any other reference resolves to the real table, which must then be on the allowlist.
    """
    child: exp.Expression = table
    node = table.parent
    while node is not None:
        if isinstance(node, exp.With):
            ctes = node.expressions
            visible = ctes if node.args.get("recursive") else ctes[: ctes.index(child)]
        else:
            with_clause = node.args.get("with") or node.args.get("with_")
            visible = with_clause.expressions if with_clause and child is not with_clause else []
        if any(cte.alias_or_name.lower() == name for cte in visible):
            return True
        child, node = node, node.parent
    return False


def _check_tables(tree: exp.Expression, allowed_tables: set[str]) -> set[str]:
    used: set[str] = set()
    for table in tree.find_all(exp.Table):
        # A table function (read_csv(...), generate_series(...), query(...)) has a call, not a name, here.
        if not isinstance(table.this, exp.Identifier):
            raise UnsafeSQLError("Table functions are not allowed.")
        name = table.name.lower()
        if not _PLAIN_NAME.match(name):
            raise UnsafeSQLError(f"Table name {name!r} is not allowed.")
        if table.args.get("catalog") or table.args.get("db"):
            raise UnsafeSQLError(f"Table {table.sql(dialect=DIALECT)} is not in the allowed set.")
        if _is_local_cte(table, name):
            continue
        if name not in allowed_tables:
            raise UnsafeSQLError(f"Table {name} is not in the allowed set.")
        used.add(name)
    return used
