"""Real send-out and weather as the forecast module sees them, and one trained forecast shared by tests."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest

from citygate.core.contracts import Forecast, LakehouseBuild
from citygate.core.run import RunContext
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.forecast.nodes import _build_forecast, register
from citygate.forecast.series import sendout_by_sector, total_sendout, weather_daily
from citygate.graph.model import NodeRegistry
from citygate.graph.testing import run_node
from tests.timing import stopwatch


@pytest.fixture(scope="session")
def by_sector(real_gold_frames) -> pd.DataFrame:
    return sendout_by_sector(real_gold_frames["fct_sendout_daily"])


@pytest.fixture(scope="session")
def sendout(by_sector) -> pd.Series:
    return total_sendout(by_sector)


@pytest.fixture(scope="session")
def weather(real_gold_frames) -> pd.DataFrame:
    return weather_daily(real_gold_frames["fct_weather_daily"])


@pytest.fixture(scope="session")
def nodes() -> NodeRegistry:
    registry = NodeRegistry()
    register(registry)
    return registry


@pytest.fixture(scope="session")
def lakehouse() -> LakehouseBuild:
    """The lakehouse artifact only orders the run; the forecast nodes read gold tables from the warehouse."""
    checks = pd.DataFrame(columns=list(LakehouseBuild.CHECK_COLUMNS))
    return LakehouseBuild(batch_id="test", passed=True, checks=checks, gold_tables=())


@dataclass(frozen=True)
class TrainedForecast:
    forecast: Forecast
    cpu_seconds: float


@pytest.fixture(scope="session")
def trained(real_gold_frames, nodes, lakehouse, tmp_path_factory) -> TrainedForecast:
    """The forecast.train node run once on the real gold tables."""
    with Warehouse() as warehouse:
        for table, frame in real_gold_frames.items():
            warehouse.replace(table, frame)
        settings = Settings(data_dir=tmp_path_factory.mktemp("forecast"))
        run = RunContext(settings, warehouse, run_id="train", graph_name="test")
        run.start()
        _build_forecast.cache_clear()  # so the time budget measures a real fit, not an earlier test's result
        with stopwatch() as timing:
            outputs = run_node(nodes.find("forecast.train"), run, inputs={"lakehouse": lakehouse})
        return TrainedForecast(outputs["forecast"], timing.cpu_seconds)
