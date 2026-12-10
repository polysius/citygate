from __future__ import annotations

import pytest

from citygate.core.warehouse import Warehouse
from tests.agent.world import build_world


@pytest.fixture
def agent_warehouse(real_gold: Warehouse) -> Warehouse:
    """``real_gold`` plus recsys gold tables and two runs of artifact tables."""
    build_world(real_gold)
    return real_gold
