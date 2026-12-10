"""A generated vision world: photos on disk and the three source tables in the warehouse."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import pytest

from citygate.core.run import RunContext
from citygate.core.settings import Settings
from citygate.vision import synth


@dataclass(frozen=True)
class VisionWorld:
    settings: Settings
    inspections: pd.DataFrame
    library: pd.DataFrame
    truth: pd.DataFrame


def read_world(settings: Settings) -> VisionWorld:
    vision_dir = settings.synthetic_dir / "vision"
    return VisionWorld(
        settings,
        pd.read_csv(vision_dir / "inspections.csv"),
        pd.read_csv(vision_dir / "library.csv"),
        pd.read_csv(vision_dir / "inspection_truth.csv"),
    )


@pytest.fixture(scope="session")
def world(tmp_path_factory: pytest.TempPathFactory) -> VisionWorld:
    """Generated once for the session; tests must not change its files."""
    settings = Settings(data_dir=tmp_path_factory.mktemp("vision-world"))
    synth.generate(settings)
    return read_world(settings)


@pytest.fixture
def vision_run(run_context: RunContext) -> RunContext:
    """A run whose warehouse holds the vision gold tables and whose data directory holds the photos.

    The data directory is private to the test, so a test may overwrite a photo.
    """
    synth.generate(run_context.settings)
    loaded = read_world(run_context.settings)
    warehouse = run_context.warehouse
    warehouse.replace("fct_inspections", loaded.inspections.assign(
        taken_on=pd.to_datetime(loaded.inspections["taken_on"]).dt.date, source="synthetic"))
    warehouse.replace("dim_defect_library", loaded.library.assign(source="synthetic"))
    warehouse.replace("eval_inspection_truth", loaded.truth.assign(source="synthetic"))
    return run_context


def photo_path(settings: Settings, relative: str) -> Path:
    return settings.resolve(relative)
