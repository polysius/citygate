"""Turn filed documents into the page-cited chunks a DocIndex holds."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from citygate.core.contracts import DocIndex
from citygate.docs.chunking import chunk_by_section
from citygate.docs.parser import parse_filing


@dataclass(frozen=True)
class FiledDocument:
    doc_id: str
    content: bytes


def build_doc_index(documents: Iterable[FiledDocument]) -> DocIndex:
    rows = []
    for document in documents:
        blocks = parse_filing(document.content).blocks
        for chunk in chunk_by_section(document.doc_id, blocks):
            rows.append({
                "doc_id": chunk.document,
                "chunk_id": chunk.chunk_id,
                "section": chunk.section,
                "first_page": chunk.first_page,
                "last_page": chunk.last_page,
                "text": chunk.text,
            })
    return DocIndex(chunks=pd.DataFrame(rows, columns=list(DocIndex.COLUMNS)))
