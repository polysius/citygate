from __future__ import annotations

from collections.abc import Iterator

import pytest

from citygate.core.run import RunContext
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.graph.model import NodeRegistry
from tests.graph.helpers import build_registry


@pytest.fixture
def pure_calls() -> list[str]:
    return []


@pytest.fixture
def registry(pure_calls) -> NodeRegistry:
    return build_registry(pure_calls)


@pytest.fixture
def run(tmp_path) -> Iterator[RunContext]:
    with Warehouse(":memory:") as warehouse:
        yield RunContext(Settings(data_dir=tmp_path), warehouse, graph_name="test")
