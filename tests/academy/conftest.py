from __future__ import annotations

from collections.abc import Iterator

import pandas as pd
import pytest

from citygate.core.warehouse import Warehouse


@pytest.fixture(scope="module")
def gold(real_gold_frames: dict[str, pd.DataFrame]) -> Iterator[Warehouse]:
    """The real-data gold tables, loaded once per test module: the SQL tests only read them."""
    with Warehouse() as warehouse:
        for table, frame in real_gold_frames.items():
            warehouse.replace(table, frame)
        yield warehouse
