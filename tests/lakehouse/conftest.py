"""A small data directory: the real files, plus a tiny synthetic file for every other catalog source.

The synthetic files are written here, not by the other modules' generators, so the lakehouse tests
depend on no other module. Each file has exactly the catalog's columns in order.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citygate.core.catalog import SOURCES, SOURCES_BY_NAME, Source
from citygate.core.contracts import DEFECT_CLASSES
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse

N_CUSTOMERS = 40
N_OFFERS = 5
N_UNITS = 12
N_CYCLES = 60
N_IMAGES = 30


def write_source(data_dir: Path, name: str, frame: pd.DataFrame) -> None:
    source = SOURCES_BY_NAME[name]
    target = data_dir / source.path
    target.parent.mkdir(parents=True, exist_ok=True)
    frame[list(source.columns)].to_csv(target, index=False)


def read_source(data_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / SOURCES_BY_NAME[name].path, dtype=str, keep_default_na=False)


def sensor_frame(rng: np.random.Generator) -> pd.DataFrame:
    source = SOURCES_BY_NAME["sensor_readings"]
    rows = []
    for fleet, units in (("history", range(1, N_UNITS + 1)), ("current", [f"A{i}" for i in range(3)])):
        for unit in units:
            for cycle in range(1, N_CYCLES + 1):
                rows.append({"fleet": fleet, "unit_id": str(unit), "cycle": cycle})
    frame = pd.DataFrame(rows)
    for column in source.columns[3:]:
        frame[column] = np.round(rng.normal(100, 5, len(frame)), 3)
    return frame


def synthetic_frames(data_dir: Path) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(3)
    asset_ids = [f"A{i}" for i in range(3)]
    customers = pd.DataFrame({
        "customer_id": [f"C{i}" for i in range(N_CUSTOMERS)],
        "segment": ["residential"] * 30 + ["commercial"] * 10,
        "town": "Boston",
        "home_age_years": rng.integers(5, 120, N_CUSTOMERS),
        "floor_area_sqft": rng.integers(800, 3000, N_CUSTOMERS),
        "heating_system": rng.choice(["gas_furnace", "boiler"], N_CUSTOMERS),
        "income_tier": rng.choice(["low", "mid", "high"], N_CUSTOMERS),
        "annual_therms": np.round(rng.uniform(300, 1500, N_CUSTOMERS), 1),
        "signup_date": "2015-06-01",
    })
    offers = pd.DataFrame({
        "offer_id": [f"O{i}" for i in range(N_OFFERS)],
        "category": ["rebate", "audit", "thermostat", "insulation", "heat_pump"],
        "title": [f"Offer {i}" for i in range(N_OFFERS)],
        "annual_therm_savings": [50.0, 20.0, 60.0, 120.0, 300.0],
        "upfront_cost_usd": [0.0, 100.0, 150.0, 2000.0, 9000.0],
        "rebate_usd": [100.0, 0.0, 50.0, 800.0, 3000.0],
        "launched_on": "2020-01-01",
    })
    interactions = pd.DataFrame({
        "customer_id": [f"C{i % N_CUSTOMERS}" for i in range(300)],
        "offer_id": [f"O{i % N_OFFERS}" for i in range(300)],
        "event": ["view", "view", "click", "enroll"] * 75,
        "ts": pd.date_range("2024-01-01", periods=300, freq="h").astype(str),
    })
    image_paths = [f"synthetic/vision/images/img_{i}.png" for i in range(N_IMAGES)]
    for relative in [*image_paths, "synthetic/docs/pages/plan.html"]:
        target = data_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(relative.encode())
    labels = [DEFECT_CLASSES[i % len(DEFECT_CLASSES)] for i in range(N_IMAGES)]
    image_ids = [f"I{i}" for i in range(N_IMAGES)]
    return {
        "assets": pd.DataFrame({
            "asset_id": asset_ids, "kind": "compressor", "station": ["S1", "S1", "S2"],
            "resource": ["pipeline", "peaking", "storage"], "capacity_share": [0.5, 0.5, 1.0],
            "x_km": [1.0, 2.0, 3.0], "y_km": [1.0, 2.0, 3.0], "elevation_m": [3.0, 5.0, 8.0],
        }),
        "sensor_readings": sensor_frame(rng),
        "sensor_truth": pd.DataFrame({"unit_id": asset_ids, "true_rul_cycles": [40.0, 80.0, 120.0]}),
        "customers": customers,
        "offers": offers,
        "interactions": interactions,
        "inspections": pd.DataFrame({
            "image_id": image_ids, "asset_id": [asset_ids[i % 3] for i in range(N_IMAGES)],
            "taken_on": "2025-03-01", "path": image_paths,
        }),
        "defect_library": pd.DataFrame({"image_id": image_ids, "label": labels, "path": image_paths}),
        "inspection_truth": pd.DataFrame({"image_id": image_ids, "true_class": labels}),
        "documents": pd.DataFrame({
            "doc_id": ["plan"], "title": ["Gas supply plan"], "kind": ["supply_plan"],
            "path": ["synthetic/docs/pages/plan.html"],
        }),
    }


def synthetic_sources() -> list[Source]:
    return [s for s in SOURCES if s.owner != "real"]


@pytest.fixture
def real_only_dir(tmp_path: Path) -> Path:
    """A data directory holding copies of the real files only."""
    real = Settings.from_env().real_dir
    shutil.copytree(real, tmp_path / "real")
    return tmp_path


@pytest.fixture
def data_dir(real_only_dir: Path) -> Path:
    """The real files plus a small synthetic file for every other source."""
    for name, frame in synthetic_frames(real_only_dir).items():
        write_source(real_only_dir, name, frame)
    return real_only_dir


@pytest.fixture
def settings(data_dir: Path) -> Settings:
    return Settings(data_dir=data_dir)


@pytest.fixture
def warehouse() -> Iterator[Warehouse]:
    with Warehouse() as wh:
        yield wh
