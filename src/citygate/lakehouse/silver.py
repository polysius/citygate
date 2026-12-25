"""Silver: typed rows that obey the rules, with every other row kept in ``silver_rejects`` and why.

Ported from lakehouse-pipeline's silver job, with the rules as data (rules.py) and DuckDB SQL in
place of Spark. Each bronze row is classified once; the silver table, the rejects and the gate's
counts all come from that one classification, so they cannot disagree.
"""

from __future__ import annotations

from pathlib import Path

from citygate.core.warehouse import Warehouse
from citygate.lakehouse.bronze import bronze_table
from citygate.lakehouse.gate import BatchStats
from citygate.lakehouse.rules import SQL_TYPES, SourceRules

REJECTS_DDL = (
    "CREATE TABLE IF NOT EXISTS silver_rejects (batch_id VARCHAR, source VARCHAR, row_json VARCHAR,"
    " reason VARCHAR)"
)


def silver_table(source: str) -> str:
    return f"silver_{source}"


def _typed_expression(column: str, type_name: str) -> str:
    """Trim the text, treat blank as missing, then cast. A failed cast is NULL, never an error."""
    blank_as_null = f'NULLIF(trim("{column}"), \'\')'
    if type_name == "text":
        return f'{blank_as_null} AS "{column}"'
    return f'TRY_CAST({blank_as_null} AS {SQL_TYPES[type_name]}) AS "{column}"'


def _type_rules(rules: SourceRules) -> list[tuple[str, str]]:
    """(reason, condition) for each column that is empty, unparseable or, for numbers, not finite."""
    found = []
    for column, type_name in rules.types.items():
        not_finite = f'("{column}" IS NOT NULL AND NOT isfinite("{column}"))' if type_name == "double" else None
        if column in rules.required:
            condition = f'"{column}" IS NULL'
            reason = f"invalid_{column}"
        else:
            # An optional column may be blank, but text in it that is not of its type is a fault.
            condition = f'("{column}" IS NULL AND "_raw_{column}" IS NOT NULL)'
            reason = f"unparseable_{column}"
        found.append((reason, f"{condition} OR {not_finite}" if not_finite else condition))
    return found


def _classify_sql(rules: SourceRules, bronze: str) -> str:
    """SQL for a temp table of typed rows plus ``_row_id`` and ``_reason`` (NULL for a good row)."""
    typed = [_typed_expression(c, t) for c, t in rules.types.items()]
    raw_for_optional = [f'NULLIF(trim("{c}"), \'\') AS "_raw_{c}"' for c in rules.optional]
    select = ", ".join(["rowid AS _row_id", *typed, *raw_for_optional])

    ordered = _type_rules(rules) + [(r.reason, r.condition) for r in rules.reject_rules]
    ordered += [(f"missing_file_{c}", f'"{c}" IN (SELECT p FROM _missing_paths)') for c in rules.path_columns]
    cases = " ".join(f"WHEN {condition} THEN '{reason}'" for reason, condition in ordered)
    checked = f'SELECT *, CASE {cases} END AS _reason FROM (SELECT {select} FROM "{bronze}")'
    return _reject_repeated_keys(checked, rules.key) if rules.key else checked


def _reject_repeated_keys(checked: str, key: tuple[str, ...]) -> str:
    """Among the rows of ``checked`` that pass every other rule, keep the first of each key.

    Ranking only valid rows means a bad row never takes the key from a later correction.
    """
    partition = ", ".join(f'"{c}"' for c in key)
    rank = f"row_number() OVER (PARTITION BY {partition}, _reason IS NULL ORDER BY _row_id)"
    reason = "CASE WHEN _reason IS NULL AND _key_rank > 1 THEN 'duplicate_key' ELSE _reason END"
    return f"SELECT * REPLACE ({reason} AS _reason) FROM (SELECT *, {rank} AS _key_rank FROM ({checked}))"


def _mark_missing_paths(warehouse: Warehouse, rules: SourceRules, bronze: str, data_dir: Path) -> None:
    """Fill ``_missing_paths`` with every path the rows name that is not a file inside the data directory."""
    root = data_dir.resolve()
    missing: list[tuple[str]] = []
    for column in rules.path_columns:
        found = warehouse.query(f'SELECT DISTINCT trim("{column}") AS p FROM "{bronze}" WHERE "{column}" IS NOT NULL')
        for relative in found["p"]:
            candidate = (root / relative).resolve()
            if not (candidate.is_file() and candidate.is_relative_to(root)):
                missing.append((relative,))
    warehouse.execute("CREATE OR REPLACE TEMP TABLE _missing_paths (p VARCHAR)")
    if missing:
        warehouse.connection.executemany("INSERT INTO _missing_paths VALUES (?)", missing)


def build_silver(warehouse: Warehouse, rules: SourceRules, batch_id: str, data_dir: Path) -> BatchStats:
    """Replace ``silver_<source>`` from bronze, add this batch's rejects, and return what the gate needs."""
    bronze = bronze_table(rules.source)
    silver = silver_table(rules.source)

    if rules.path_columns:
        _mark_missing_paths(warehouse, rules, bronze, data_dir)

    warehouse.execute(f"CREATE OR REPLACE TEMP TABLE _classified AS {_classify_sql(rules, bronze)}")

    columns = ", ".join(f'"{c}"' for c in rules.columns)
    warehouse.execute(
        f'CREATE OR REPLACE TABLE "{silver}" AS SELECT {columns} FROM _classified'
        " WHERE _reason IS NULL ORDER BY _row_id"
    )
    warehouse.execute(
        "INSERT INTO silver_rejects"
        f' SELECT ?, ?, to_json(b), c._reason FROM _classified c JOIN "{bronze}" b ON b.rowid = c._row_id'
        " WHERE c._reason IS NOT NULL ORDER BY c._row_id",
        [batch_id, rules.source],
    )
    return _measure(warehouse, rules)


def _measure(warehouse: Warehouse, rules: SourceRules) -> BatchStats:
    null_counts = ", ".join(f'count(*) FILTER (WHERE "{c}" IS NULL) AS "{c}"' for c in rules.required)
    counts = warehouse.query(f"SELECT count(*) AS _rows, count(_reason) AS _rejects, {null_counts} FROM _classified")
    row = counts.iloc[0]
    periods: tuple = ()
    if rules.period_column:
        # Only rows that reach silver cover a period: a rejected row leaves a hole for every reader.
        column = rules.period_column
        found = warehouse.connection.execute(
            f'SELECT DISTINCT "{column}" FROM _classified WHERE _reason IS NULL'
        ).fetchall()
        periods = tuple(row[0] for row in found)
    return BatchStats(
        rows=int(row["_rows"]),
        rejects=int(row["_rejects"]),
        null_counts={c: int(row[c]) for c in rules.required},
        periods=periods,
    )
