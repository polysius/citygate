"""One execution of a decision graph: its id, its warehouse, and where its artifacts go."""

from __future__ import annotations

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import pandas as pd

from citygate.core.contracts import Artifact
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse


def new_run_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid.uuid4().hex[:6]


@dataclass
class RunContext:
    """What a node needs besides its pins.

    The interpreter calls ``save`` for every artifact a node sets on an output, passing the
    artifacts the node read from its inputs. Nodes never call it themselves.
    """

    settings: Settings
    warehouse: Warehouse
    run_id: str = field(default_factory=new_run_id)
    graph_name: str = ""
    variables: dict[str, Any] = field(default_factory=dict)
    saved: dict[str, Artifact] = field(default_factory=dict)

    def start(self) -> None:
        self.warehouse.execute(
            "CREATE TABLE IF NOT EXISTS runs (run_id VARCHAR, graph VARCHAR, variables_json VARCHAR,"
            " started_at TIMESTAMPTZ, finished_at TIMESTAMPTZ, status VARCHAR)"
        )
        self.warehouse.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?, NULL, 'running')",
            [self.run_id, self.graph_name, json.dumps(self.variables, default=str, sort_keys=True),
             datetime.now(UTC)],
        )

    def finish(self, status: str) -> None:
        self.warehouse.execute(
            "UPDATE runs SET finished_at = ?, status = ? WHERE run_id = ?",
            [datetime.now(UTC), status, self.run_id],
        )

    def save(self, artifact: Artifact, *, node_id: int, node_type: str, consumed: Sequence[Artifact]) -> None:
        """Persist ``artifact`` and record that it was computed from ``consumed``. Saving twice is a no-op."""
        if artifact.id in self.saved:
            return
        self.saved[artifact.id] = artifact
        for table, frame in artifact.tables().items():
            stamped = frame.copy()
            stamped.insert(0, "artifact_id", artifact.id)
            stamped.insert(0, "run_id", self.run_id)
            self.warehouse.append(table, stamped)
        self.warehouse.append("artifacts", pd.DataFrame([{
            "run_id": self.run_id,
            "artifact_id": artifact.id,
            "kind": artifact.KIND,
            "node_id": node_id,
            "node_type": node_type,
            "created_at": datetime.now(UTC),
        }]))
        upstream = sorted({a.id for a in consumed if a.id != artifact.id})
        if upstream:
            self.warehouse.append("lineage", pd.DataFrame({
                "run_id": self.run_id,
                "artifact_id": artifact.id,
                "consumed_artifact_id": upstream,
            }))

    def latest(self, kind: str) -> Artifact | None:
        """The most recent artifact of ``kind`` saved in this run, for nodes that summarise a run."""
        found = [a for a in self.saved.values() if kind == a.KIND]
        return found[-1] if found else None
