"""Graph nodes for the docs module: index the filings, then read the supply terms from the plan."""

from __future__ import annotations

from citygate.docs.index import FiledDocument, build_doc_index
from citygate.docs.supply_terms import read_supply_terms
from citygate.graph.model import NodeDescription, NodeKind, NodeRegistry, exec_in, exec_out, pin


def _index(ctx) -> None:
    ctx.input("lakehouse")  # records lineage and fails if the build has not run; exec wires order the run
    documents = ctx.run.warehouse.query("SELECT doc_id, path FROM dim_document ORDER BY doc_id")
    filed = [
        FiledDocument(row.doc_id, ctx.run.settings.resolve(row.path).read_bytes())
        for row in documents.itertuples()
    ]
    ctx.set("index", build_doc_index(filed))


def _supply_terms(ctx) -> None:
    ctx.input("lakehouse")
    ctx.set("terms", read_supply_terms(ctx.input("index").chunks))


def register(registry: NodeRegistry) -> None:
    registry.register(NodeDescription(
        id="docs.index", title="Index filed documents", category="Docs",
        tooltip="Parse every filed document into page-cited chunks for retrieval.",
        kind=NodeKind.ACTION,
        inputs=(exec_in(), pin("lakehouse", "LakehouseBuild")),
        outputs=(exec_out(), pin("index", "DocIndex")),
        run=_index,
    ))
    registry.register(NodeDescription(
        id="docs.supply_terms", title="Read supply terms", category="Docs",
        tooltip="Read the contracted supply terms from the filed gas supply plan, each with its page.",
        kind=NodeKind.ACTION,
        inputs=(exec_in(), pin("index", "DocIndex"), pin("lakehouse", "LakehouseBuild")),
        outputs=(exec_out(), pin("terms", "SupplyTerms")),
        run=_supply_terms,
    ))
