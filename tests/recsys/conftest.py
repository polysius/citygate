"""Shared worlds. The full-size run is built once per session: it is the slowest thing in this module."""

from __future__ import annotations

import pytest

from citygate.recsys.pipeline import run_recsys
from citygate.recsys.synth import make_world

SEED = 7


@pytest.fixture(scope="session")
def world():
    return make_world(SEED)


@pytest.fixture(scope="session")
def full_result(world):
    customers, offers, events = world
    return run_recsys(customers, offers, events, seed=SEED)


def load_world(warehouse, customers, offers, events) -> None:
    """Put a world into a warehouse under its gold table names."""
    warehouse.replace("dim_customer", customers.assign(source="synthetic"))
    warehouse.replace("dim_offer", offers.assign(source="synthetic"))
    warehouse.replace("fct_interactions", events.assign(source="synthetic"))
