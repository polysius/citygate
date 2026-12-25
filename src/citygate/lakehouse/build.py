"""The lakehouse build: bronze, silver, quality gate and gold for every catalog source that exists.

A source whose file is unchanged since its last good load is skipped. A source that fails the gate
is quarantined: its bronze and silver tables are kept for review, but no gold table that needs it is
rebuilt, so every module keeps reading the last good gold.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum

import pandas as pd

from citygate.core.catalog import SOURCES, SOURCES_BY_NAME, Provenance, Source
from citygate.core.contracts import LakehouseBuild
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.lakehouse.alert import format_alert
from citygate.lakehouse.bronze import (
    MANIFEST_DDL,
    SourceFileError,
    last_manifest_row,
    load_bronze,
    sha256_of,
)
from citygate.lakehouse.gate import CheckResult, evaluate_batch
from citygate.lakehouse.gold import GOLD_SPECS, MART_SPECS, build_gold_table, build_mart
from citygate.lakehouse.rules import RULES
from citygate.lakehouse.silver import REJECTS_DDL, build_silver, silver_table
from citygate.lakehouse.thresholds import HISTORY_BATCHES

QUALITY_DDL = (
    'CREATE TABLE IF NOT EXISTS quality_runs (batch_id VARCHAR, source VARCHAR, "check" VARCHAR,'
    " passed BOOLEAN, detail VARCHAR, checked_at TIMESTAMPTZ)"
)


class Status(StrEnum):
    LOADED = "loaded"
    SKIPPED = "skipped"  # unchanged since the last good load
    ABSENT = "absent"  # a synthetic file that has not been generated


@dataclass(frozen=True)
class SourceOutcome:
    status: Status
    checks: tuple[CheckResult, ...]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)


@dataclass
class _Build:
    settings: Settings
    warehouse: Warehouse
    batch_id: str
    outcomes: dict[str, SourceOutcome] = field(default_factory=dict)


def new_batch_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]


def _select_sources(names: Iterable[str] | None) -> tuple[Source, ...]:
    if names is None:
        return SOURCES
    wanted = set(names)
    unknown = wanted - set(SOURCES_BY_NAME)
    if unknown:
        raise ValueError(f"unknown lakehouse sources {sorted(unknown)}")
    return tuple(s for s in SOURCES if s.name in wanted)


def _ensure_tables(warehouse: Warehouse) -> None:
    for ddl in (MANIFEST_DDL, QUALITY_DDL, REJECTS_DDL):
        warehouse.execute(ddl)


# --- What an earlier build left behind ----------------------------------------------------------


def _batch_passed(warehouse: Warehouse, batch_id: str, source: str) -> bool:
    """True when the batch recorded checks for the source and none failed. A batch with no checks crashed."""
    found = warehouse.query(
        "SELECT count(*) AS n, count(*) FILTER (WHERE NOT passed) AS failed FROM quality_runs"
        " WHERE batch_id = ? AND source = ?",
        [batch_id, source],
    ).iloc[0]
    return found["n"] > 0 and found["failed"] == 0


def _is_healthy(warehouse: Warehouse, source: str) -> bool:
    """The source's silver table exists and came from a load that passed the gate."""
    previous = last_manifest_row(warehouse, source)
    return (
        previous is not None
        and warehouse.has_table(silver_table(source))
        and _batch_passed(warehouse, previous.batch_id, source)
    )


def _own_gold_exists(warehouse: Warehouse, source: str) -> bool:
    return all(warehouse.has_table(spec.table) for spec in GOLD_SPECS if spec.inputs == (source,))


def _row_count_history(warehouse: Warehouse, source: str, current_batch: str) -> list[int]:
    """Row counts of the source's recent loads that passed the gate, newest first."""
    found = warehouse.query(
        'SELECT m.batch_id, m."rows" FROM bronze_manifest m WHERE m.source = ? AND m.batch_id <> ?'
        " ORDER BY m.loaded_at DESC, m.rowid DESC",
        [source, current_batch],
    )
    history = []
    for batch_id, rows in zip(found["batch_id"], found["rows"], strict=True):
        if _batch_passed(warehouse, batch_id, source):
            history.append(int(rows))
        if len(history) == HISTORY_BATCHES:
            break
    return history


# --- One source -------------------------------------------------------------------------------------


def _process_source(build: _Build, source: Source) -> SourceOutcome:
    warehouse = build.warehouse
    path = build.settings.resolve(source.path)

    if not path.is_file():
        # A real file is committed, so its absence is a fault. A synthetic one may simply not have been generated.
        is_real = source.provenance is Provenance.REAL
        note = f"{source.path} is missing" if is_real else f"{source.path} not generated; skipped"
        return SourceOutcome(Status.ABSENT, (CheckResult("source_file", not is_real, note),))

    sha256 = sha256_of(path)
    previous = last_manifest_row(warehouse, source.name)
    if (
        previous is not None
        and previous.sha256 == sha256
        and _is_healthy(warehouse, source.name)
        and _own_gold_exists(warehouse, source.name)
    ):
        detail = f"unchanged since batch {previous.batch_id}; skipped"
        return SourceOutcome(Status.SKIPPED, (CheckResult("checksum", True, detail),))

    try:
        load_bronze(warehouse, source, path, sha256, build.batch_id)
    except SourceFileError as error:
        return SourceOutcome(Status.LOADED, (CheckResult(error.check, False, error.detail),))

    rules = RULES[source.name]
    stats = build_silver(warehouse, rules, build.batch_id, build.settings.data_dir)
    history = _row_count_history(warehouse, source.name, build.batch_id)
    return SourceOutcome(Status.LOADED, evaluate_batch(stats, rules, history))


def _record_quality_runs(warehouse: Warehouse, batch_id: str, source: str, checks: Iterable[CheckResult]) -> None:
    now = datetime.now(UTC)
    warehouse.connection.executemany(
        "INSERT INTO quality_runs VALUES (?, ?, ?, ?, ?, ?)",
        [(batch_id, source, c.name, c.passed, c.detail, now) for c in checks],
    )


# --- Gold ---------------------------------------------------------------------------------------------


def _build_gold(build: _Build) -> tuple[str, ...]:
    """Rebuild the gold tables and marts whose inputs changed and are healthy. Returns those now current."""
    warehouse, data_dir = build.warehouse, build.settings.data_dir
    loaded = {s for s, outcome in build.outcomes.items() if outcome.status is Status.LOADED and outcome.passed}
    healthy = {s.name for s in SOURCES if _is_healthy(warehouse, s.name)}

    rebuilt: set[str] = set()
    current: list[str] = []
    for spec in GOLD_SPECS:
        if not all(source in healthy for source in spec.inputs):
            continue  # an input is quarantined or has never loaded: keep whatever gold exists
        if any(source in loaded for source in spec.inputs) or not warehouse.has_table(spec.table):
            build_gold_table(warehouse, spec, data_dir)
            rebuilt.add(spec.table)
        current.append(spec.table)

    for mart in MART_SPECS:
        if not all(table in current for table in mart.inputs):
            continue
        if any(table in rebuilt for table in mart.inputs) or not warehouse.has_table(mart.name):
            build_mart(warehouse, mart)
        current.append(mart.name)
    return tuple(current)


# --- Public API ---------------------------------------------------------------------------------------


def build_lakehouse(
    settings: Settings,
    warehouse: Warehouse,
    sources: Iterable[str] | None = None,
    *,
    batch_id: str | None = None,
) -> LakehouseBuild:
    """Load, clean, gate and publish every catalog source in ``sources`` (default all) that has a file.

    A missing synthetic file is skipped with a note in ``checks``; a missing real file fails the build.
    ``gold_tables`` names the gold tables and marts that are current: built from sources that all
    passed their last gate.
    """
    selected = _select_sources(sources)
    _ensure_tables(warehouse)
    build = _Build(settings, warehouse, batch_id or new_batch_id())

    rows = []
    for source in selected:
        outcome = _process_source(build, source)
        build.outcomes[source.name] = outcome
        if outcome.status is Status.LOADED or not outcome.passed:
            _record_quality_runs(warehouse, build.batch_id, source.name, outcome.checks)
        rows += [
            {"source": source.name, "check": c.name, "passed": c.passed, "detail": c.detail}
            for c in outcome.checks
        ]

    gold_tables = _build_gold(build)
    checks = pd.DataFrame(rows, columns=list(LakehouseBuild.CHECK_COLUMNS))
    return LakehouseBuild(
        batch_id=build.batch_id,
        passed=bool(checks["passed"].all()),
        checks=checks,
        gold_tables=gold_tables,
    )


def alerts(build: LakehouseBuild, warehouse: Warehouse) -> list[str]:
    """One formatted alert for each source that failed a check in ``build``, for the run log."""
    texts = []
    for source, rows in build.checks.groupby("source", sort=False):
        results = [CheckResult(r.check, bool(r.passed), r.detail) for r in rows.itertuples()]
        if not all(r.passed for r in results):
            kept = [s.table for s in GOLD_SPECS if source in s.inputs and warehouse.has_table(s.table)]
            texts.append(format_alert(str(source), build.batch_id, results, kept_gold=kept))
    return texts
