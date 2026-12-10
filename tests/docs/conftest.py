"""Fixtures for the docs tests: filings written into a temporary data directory."""

from __future__ import annotations

import pytest

from citygate.core.contracts import DocIndex
from citygate.core.settings import Settings
from citygate.docs.index import FiledDocument, build_doc_index
from citygate.docs.synth import generate


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path)


def index_filings(settings: Settings) -> DocIndex:
    """Parse and chunk every filing in the data directory, as the docs.index node does."""
    paths = [p for p in sorted((settings.synthetic_dir / "docs" / "files").glob("*.html"))]
    return build_doc_index(FiledDocument(p.stem, p.read_bytes()) for p in paths)


@pytest.fixture
def filed_index(settings) -> DocIndex:
    generate(settings)
    return index_filings(settings)
