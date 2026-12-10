"""The column catalogue: one searchable document per column the agent may query.

Documents come from the live warehouse, so a table a run has just written is searchable at once:

* gold tables, described by ``citygate.core.catalog.GOLD_TABLES``;
* lakehouse marts (``citygate.lakehouse.MARTS``), described by the lakehouse itself;
* every ``art_*`` artifact table present, with a short hand-written description per kind;
* the run store (``runs`` and ``artifacts``), so a question can pick the latest run.

Scoring truth tables (``eval_*``) and bronze, silver and reject tables are left out on purpose: the
agent never reads the answers a model is scored against.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from citygate.agent.domains import CITYGATE, Domain
from citygate.core.catalog import GOLD_BY_NAME
from citygate.core.warehouse import Warehouse
from citygate.lakehouse import MARTS

RUN_STORE_TABLES = ("runs", "artifacts")
MART_DESCRIPTIONS = {mart.name: mart.description for mart in MARTS}
ARTIFACT_PREFIX = "art_"


class Layer(StrEnum):
    GOLD = "gold"
    MART = "mart"
    ARTIFACT = "artifact"
    RUN_STORE = "run store"


@dataclass(frozen=True)
class ColumnDoc:
    table: str
    column: str
    data_type: str
    layer: Layer
    text: str  # what gets indexed for retrieval

    @property
    def key(self) -> str:
        return f"{self.table}.{self.column}"


def layer_of(table: str) -> Layer | None:
    """Which layer a warehouse table belongs to, or None when the agent must not see it."""
    if table in GOLD_BY_NAME and not table.startswith("eval_"):
        return Layer.GOLD
    if table.startswith(ARTIFACT_PREFIX):
        return Layer.ARTIFACT
    if table in MART_DESCRIPTIONS:
        return Layer.MART
    if table in RUN_STORE_TABLES:
        return Layer.RUN_STORE
    return None


def table_description(table: str, layer: Layer, domain: Domain) -> str:
    if table in domain.table_notes:
        return domain.table_notes[table]
    if layer is Layer.GOLD:
        return GOLD_BY_NAME[table].description
    if layer is Layer.ARTIFACT:
        return "Artifact table written by a run; every run keeps its own rows."
    if layer is Layer.MART:
        return MART_DESCRIPTIONS[table]
    return "Run store table."


def describe_column(table: str, column: str, data_type: str, description: str) -> str:
    """Plain-language text for retrieval: names split into words plus the table's role."""
    return f"{table.replace('_', ' ')}: {column.replace('_', ' ')} ({data_type}). {description}"


def build_catalogue(warehouse: Warehouse, domain: Domain = CITYGATE) -> list[ColumnDoc]:
    rows = warehouse.connection.execute(
        "SELECT table_name, column_name, data_type FROM information_schema.columns"
        " WHERE table_schema = 'main' ORDER BY table_name, ordinal_position"
    ).fetchall()
    docs = []
    for table, column, data_type in rows:
        layer = layer_of(table)
        if layer is None:
            continue
        description = table_description(table, layer, domain)
        docs.append(ColumnDoc(table, column, data_type, layer, describe_column(table, column, data_type, description)))
    return docs
