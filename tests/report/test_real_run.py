"""The brief's promise, checked against a full run of the decision graph."""

from __future__ import annotations

import shutil

import pytest

from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.pipeline import DECISION_CYCLE, run_pipeline
from citygate.report.evidence import Scope
from citygate.report.sections_drivers import champion_sql
from tests.report.claim_checks import assert_claims_hold


@pytest.mark.slow
def test_every_claim_of_a_real_brief_holds_in_the_warehouse(tmp_path):
    shutil.copytree(Settings.from_env().real_dir, tmp_path / "real")
    settings = Settings(data_dir=tmp_path)
    with Warehouse(settings.warehouse_path) as warehouse:
        outcome = run_pipeline(settings, DECISION_CYCLE, warehouse=warehouse)
        assert outcome.result.status == "ok", outcome.result.error
        claims = warehouse.query("SELECT * FROM art_brief_claims WHERE run_id = ?", [outcome.run.run_id])
        assert_claims_hold(warehouse, claims)

        # The brief re-derives the champion in SQL. It must agree with the model the forecast module promoted,
        # or the brief would cite a champion the twin never used.
        forecast = outcome.run.latest("Forecast")
        derived = warehouse.query(champion_sql(Scope(outcome.run.run_id, forecast)))["value"].iloc[0]
        assert derived == forecast.champion
