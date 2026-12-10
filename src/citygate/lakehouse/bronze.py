"""Bronze: a source file's rows as text, loaded once per distinct file.

Ported from lakehouse-pipeline's ingest/loader.py. A load is identified by the file's sha256 and
is recorded in ``bronze_manifest`` only after the bronze table is written, so a crash in between
leaves a table the manifest does not vouch for and the next build loads the file again. The table
is replaced, not appended to, so a redo never duplicates rows.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from citygate.core.catalog import Source
from citygate.core.warehouse import Warehouse

MANIFEST_DDL = (
    "CREATE TABLE IF NOT EXISTS bronze_manifest (batch_id VARCHAR, source VARCHAR, path VARCHAR,"
    ' sha256 VARCHAR, "rows" BIGINT, loaded_at TIMESTAMPTZ)'
)


class SourceFileError(Exception):
    """The file cannot become a bronze table. ``check`` names the quality check that reports it."""

    def __init__(self, check: str, detail: str) -> None:
        super().__init__(detail)
        self.check = check
        self.detail = detail


@dataclass(frozen=True)
class ManifestRow:
    batch_id: str
    sha256: str
    rows: int


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def bronze_table(source: str) -> str:
    return f"bronze_{source}"


def last_manifest_row(warehouse: Warehouse, source: str) -> ManifestRow | None:
    found = warehouse.query(
        'SELECT batch_id, sha256, "rows" FROM bronze_manifest WHERE source = ?'
        " ORDER BY loaded_at DESC, rowid DESC LIMIT 1",
        [source],
    )
    if found.empty:
        return None
    row = found.iloc[0]
    return ManifestRow(str(row["batch_id"]), str(row["sha256"]), int(row["rows"]))


def load_bronze(warehouse: Warehouse, source: Source, path: Path, sha256: str, batch_id: str) -> int:
    """Replace ``bronze_<source>`` with the file's rows as text, then record the load. Returns the row count.

    Raises SourceFileError, leaving any earlier bronze table and the manifest untouched, when the file
    cannot be read as CSV or lacks a catalog column.
    """
    table = bronze_table(source.name)
    columns = ", ".join(f'"{c}"' for c in source.columns)
    reader = "read_csv(?, header = true, all_varchar = true)"
    try:
        present = set(warehouse.query(f"SELECT * FROM {reader} LIMIT 0", [path.as_posix()]).columns)
        missing = [c for c in source.columns if c not in present]
        if missing:
            raise SourceFileError("schema", f"columns missing from {source.path}: {', '.join(missing)}")
        warehouse.execute(
            f'CREATE OR REPLACE TABLE "{table}" AS SELECT {columns} FROM {reader}', [path.as_posix()]
        )
    except duckdb.Error as error:
        raise SourceFileError("readable", f"{source.path} is not a readable CSV: {error}") from error

    rows = int(warehouse.query(f'SELECT count(*) AS n FROM "{table}"')["n"].iloc[0])
    warehouse.execute(
        "INSERT INTO bronze_manifest VALUES (?, ?, ?, ?, ?, ?)",
        [batch_id, source.name, source.path, sha256, rows, datetime.now(UTC)],
    )
    return rows
