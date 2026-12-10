"""The DuckDB warehouse every module reads from and the run store writes to."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import duckdb
import pandas as pd


class Warehouse:
    """A DuckDB database file (or ``:memory:``) with a pandas-shaped interface."""

    def __init__(self, path: Path | str = ":memory:", *, read_only: bool = False) -> None:
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self.path = str(path)
        self._connection = duckdb.connect(self.path, read_only=read_only)

    def __enter__(self) -> Warehouse:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._connection.close()

    @property
    def connection(self) -> duckdb.DuckDBPyConnection:
        return self._connection

    def query(self, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
        return self._connection.execute(sql, params or []).df()

    def execute(self, sql: str, params: list[Any] | None = None) -> None:
        self._connection.execute(sql, params or [])

    def has_table(self, name: str) -> bool:
        found = self._connection.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]
        ).fetchone()
        return bool(found and found[0])

    def tables(self) -> list[str]:
        rows = self._connection.execute(
            "SELECT table_name FROM information_schema.tables ORDER BY table_name"
        ).fetchall()
        return [r[0] for r in rows]

    def replace(self, table: str, frame: pd.DataFrame) -> None:
        """Make ``table`` hold exactly the rows of ``frame``."""
        self._connection.register("_incoming", frame)
        try:
            self._connection.execute(f'CREATE OR REPLACE TABLE "{table}" AS SELECT * FROM _incoming')
        finally:
            self._connection.unregister("_incoming")

    def append(self, table: str, frame: pd.DataFrame) -> None:
        """Add the rows of ``frame`` to ``table``, matching columns by name; creates the table if needed.

        A column the table lacks is added first, so artifact tables can grow a column between versions.
        """
        if frame.empty and self.has_table(table):
            return
        self._connection.register("_incoming", frame)
        try:
            if not self.has_table(table):
                self._connection.execute(f'CREATE TABLE "{table}" AS SELECT * FROM _incoming')
                return
            existing = set(self.query(f'SELECT * FROM "{table}" LIMIT 0').columns)
            for column in frame.columns:
                if column not in existing:
                    sql_type = self._connection.execute(
                        f'SELECT typeof("{column}") FROM _incoming LIMIT 1'
                    ).fetchone()
                    column_type = sql_type[0] if sql_type else "VARCHAR"
                    self._connection.execute(f'ALTER TABLE "{table}" ADD COLUMN "{column}" {column_type}')
            self._connection.execute(f'INSERT INTO "{table}" BY NAME SELECT * FROM _incoming')
        finally:
            self._connection.unregister("_incoming")
