"""Fixtures shared by every module's tests.

``real_gold`` is a warehouse holding the gold tables that rest on real data, built the
plain way (typed reads, no quality gate). Module tests use it so they do not depend on
the lakehouse module; the lakehouse's own tests check that its gold matches these tables.
"""

from __future__ import annotations

from collections.abc import Iterator

import pandas as pd
import pytest

from citygate.core.catalog import Provenance
from citygate.core.run import RunContext
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.world.fleet import fleet_frame
from citygate.world.sendout import disaggregate, weather_with_hdd

REAL_DIR = Settings.from_env().real_dir


def build_real_gold(warehouse: Warehouse) -> None:
    weather = pd.read_csv(REAL_DIR / "boston_daily_temps.csv")
    gas = pd.read_csv(REAL_DIR / "ma_gas_monthly.csv", parse_dates=["month"])
    counts = pd.read_csv(REAL_DIR / "ma_customers_annual.csv")

    daily = weather_with_hdd(weather)
    daily["date"] = daily["date"].dt.date
    warehouse.replace("fct_weather_daily", daily.assign(source=Provenance.REAL.value))

    gas_gold = gas.assign(month=gas["month"].dt.date, source=Provenance.REAL.value)
    warehouse.replace("fct_gas_monthly", gas_gold)

    sendout = disaggregate(gas, weather)
    sendout["date"] = sendout["date"].dt.date
    warehouse.replace("fct_sendout_daily", sendout.assign(source=Provenance.DERIVED.value))

    warehouse.replace("dim_customer_counts", counts.assign(source=Provenance.REAL.value))
    warehouse.replace("dim_asset", fleet_frame().assign(source=Provenance.SYNTHETIC.value))


@pytest.fixture(scope="session")
def real_gold_frames() -> dict[str, pd.DataFrame]:
    """The real-data gold tables as frames, built once per test session."""
    with Warehouse() as warehouse:
        build_real_gold(warehouse)
        return {t: warehouse.query(f'SELECT * FROM "{t}"') for t in warehouse.tables()}


@pytest.fixture
def real_gold(real_gold_frames, tmp_path) -> Iterator[Warehouse]:
    """A fresh in-memory warehouse with the real-data gold tables loaded."""
    with Warehouse() as warehouse:
        for table, frame in real_gold_frames.items():
            warehouse.replace(table, frame)
        yield warehouse


@pytest.fixture
def run_context(real_gold, tmp_path) -> RunContext:
    """A run over ``real_gold`` whose data directory is a temporary folder."""
    run = RunContext(Settings(data_dir=tmp_path), real_gold, run_id="test-run", graph_name="test")
    run.start()
    return run
