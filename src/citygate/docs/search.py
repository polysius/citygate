"""Keyword search over a DocIndex that returns each hit with its citation."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from citygate.core.contracts import Citation, DocIndex
from citygate.docs.bm25 import Bm25Index
from citygate.docs.chunking import Chunk


@dataclass(frozen=True)
class CitedHit:
    text: str
    score: float
    citation: Citation


def _chunks(frame: pd.DataFrame) -> list[Chunk]:
    return [
        Chunk(
            chunk_id=row.chunk_id,
            document=row.doc_id,
            section=row.section if isinstance(row.section, str) else None,
            first_page=int(row.first_page),
            last_page=int(row.last_page),
            text=row.text,
        )
        for row in frame.itertuples()
    ]


def cited_search(index: DocIndex, query: str, k: int) -> list[CitedHit]:
    """The ``k`` best chunks for ``query``, each citing the first page it spans."""
    hits = Bm25Index(_chunks(index.chunks)).search(query, k)
    return [
        CitedHit(hit.chunk.text, hit.score, Citation(hit.chunk.document, hit.chunk.first_page, hit.chunk.section or ""))
        for hit in hits
    ]
