from __future__ import annotations

from collections.abc import Iterator

import pytest

from citygate.core.run import RunContext
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.report import BriefContext
from tests.report.builders import make_artifacts

VARIABLES = {"storm_surge_m": 2.0, "uptake_scale": 1.25}


@pytest.fixture
def run(tmp_path) -> Iterator[RunContext]:
    with Warehouse() as warehouse:
        context = RunContext(
            Settings(data_dir=tmp_path), warehouse, run_id="run-1", graph_name="winter", variables=dict(VARIABLES),
        )
        context.start()
        yield context


@pytest.fixture
def brief_context(run) -> BriefContext:
    from datetime import date

    return BriefContext(run_id=run.run_id, graph_name=run.graph_name, as_of=date(2026, 10, 31), variables=VARIABLES)


@pytest.fixture
def artifacts(run):
    built = make_artifacts()
    save_all(run, built)
    return built


def save_all(run: RunContext, built) -> None:
    for artifact in vars(built).values():
        run.save(artifact, node_id=0, node_type="test", consumed=[])
