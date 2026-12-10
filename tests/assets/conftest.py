"""Fixtures for the assets tests: the synthetic fleets written once, and a warehouse that holds them."""

from __future__ import annotations

import pandas as pd
import pytest

from citygate.assets import synth
from citygate.assets.health import train_health
from citygate.core.catalog import SOURCES_BY_NAME, Provenance
from citygate.core.settings import Settings


@pytest.fixture(scope="session")
def written_fleet(tmp_path_factory) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ``sensor_readings`` and ``sensor_truth`` files that ``synth.generate`` writes, read back."""
    settings = Settings(data_dir=tmp_path_factory.mktemp("assets_data"))
    synth.generate(settings)
    readings = pd.read_csv(settings.resolve(SOURCES_BY_NAME["sensor_readings"].path))
    truth = pd.read_csv(settings.resolve(SOURCES_BY_NAME["sensor_truth"].path))
    return readings, truth


@pytest.fixture(scope="session")
def history(written_fleet) -> pd.DataFrame:
    readings, _ = written_fleet
    return readings[readings["fleet"] == "history"]


@pytest.fixture(scope="session")
def current(written_fleet) -> pd.DataFrame:
    readings, _ = written_fleet
    return readings[readings["fleet"] == "current"]


@pytest.fixture(scope="session")
def trained(history):
    return train_health(history, seed=Settings.from_env().seed)


@pytest.fixture
def sensor_gold(run_context, written_fleet):
    """The run's warehouse with the sensor gold tables loaded, as the lakehouse would build them."""
    readings, truth = written_fleet
    provenance = Provenance.SYNTHETIC.value
    run_context.warehouse.replace("fct_sensor_readings", readings.assign(source=provenance))
    run_context.warehouse.replace("eval_sensor_truth", truth.assign(source=provenance))
    return run_context
