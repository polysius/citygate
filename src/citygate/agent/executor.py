"""Run a validated SELECT with a row cap and a timeout."""

from __future__ import annotations

import contextlib
import threading
from dataclasses import dataclass
from typing import Any

import duckdb

from citygate.core.warehouse import Warehouse

DEFAULT_ROW_CAP = 200
DEFAULT_TIMEOUT_S = 10.0

# DuckDB settings belong to the database instance, which concurrent requests on one file share.
_SEALING = threading.Lock()


class QueryError(RuntimeError):
    """The database rejected the query or it ran too long. The message is safe to show the model."""


@dataclass(frozen=True)
class QueryResult:
    columns: tuple[str, ...]
    rows: tuple[tuple[Any, ...], ...]
    truncated: bool  # more rows existed than the cap


def disable_external_access(warehouse: Warehouse) -> None:
    """Stop SQL on this database from reading or writing files and URLs, for as long as it stays open.

    Locking the configuration stops later SQL from switching access back on, so a query that got past
    the guard still cannot leave the warehouse.
    """
    connection = warehouse.connection
    with _SEALING:
        (external_access, locked), = connection.execute(
            "SELECT current_setting('enable_external_access'), current_setting('lock_configuration')"
        ).fetchall()
        if external_access:
            connection.execute("SET enable_external_access = false")
        if not locked:
            connection.execute("SET lock_configuration = true")


def run_query(
    warehouse: Warehouse, sql: str, *, row_cap: int = DEFAULT_ROW_CAP, timeout_s: float = DEFAULT_TIMEOUT_S
) -> QueryResult:
    """Execute ``sql`` on its own cursor, so an interrupt or error never touches other users of the warehouse.

    The transaction is rolled back at the end as a second layer behind the guard, which is the real
    barrier. DuckDB has no statement timeout, so a timer interrupts the cursor instead.
    """
    cursor = warehouse.connection.cursor()
    timer = threading.Timer(timeout_s, cursor.interrupt)
    try:
        cursor.execute("BEGIN TRANSACTION")
        timer.start()
        cursor.execute(sql)
        columns = tuple(column[0] for column in cursor.description)
        fetched = cursor.fetchmany(row_cap + 1)
    except duckdb.InterruptException as error:
        raise QueryError(f"Query timed out after {timeout_s:g} seconds.") from error
    except duckdb.Error as error:
        raise QueryError(str(error)) from error
    finally:
        timer.cancel()
        _rollback(cursor)
        cursor.close()
    rows = tuple(tuple(row) for row in fetched[:row_cap])
    return QueryResult(columns=columns, rows=rows, truncated=len(fetched) > row_cap)


def _rollback(cursor: duckdb.DuckDBPyConnection) -> None:
    # The transaction may already have ended, for example after an interrupt.
    with contextlib.suppress(duckdb.Error):
        cursor.execute("ROLLBACK")
