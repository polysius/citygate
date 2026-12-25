"""The two graph nodes on the real gold tables, and the questions a user would ask of their output."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from citygate.core.plan import as_of, plan_year
from citygate.core.run import RunContext
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.forecast.drift import hdd_drift_psi, psi
from citygate.forecast.train import build_forecast
from citygate.graph.testing import run_node

TIME_BUDGET_SECONDS = 60


@pytest.fixture(scope="module")
def scenario_runs(trained, nodes, lakehouse, real_gold_frames, tmp_path_factory):
    """forecast.scenarios run with no shift, 5F colder and 5F warmer, and the seconds the unshifted run took."""
    with Warehouse() as warehouse:
        for table, frame in real_gold_frames.items():
            warehouse.replace(table, frame)
        run = RunContext(Settings(data_dir=tmp_path_factory.mktemp("scn")), warehouse, run_id="scn", graph_name="test")
        run.start()
        runs, seconds = {}, 0.0
        for label, shift in (("base", 0.0), ("colder", -5.0), ("warmer", 5.0)):
            started = time.perf_counter()
            out = run_node(
                nodes.find("forecast.scenarios"), run,
                inputs={"forecast": trained.forecast, "lakehouse": lakehouse, "temperature_shift_f": shift},
            )
            runs[label] = out["scenarios"]
            seconds = time.perf_counter() - started if label == "base" else seconds
        runs["months"], runs["seconds"] = plan_year(warehouse), seconds
        runs["as_of"] = as_of(warehouse)
        return runs


def test_train_forecasts_30_days_from_the_day_after_the_last_send_out_date(trained, real_gold_frames):
    last = pd.Timestamp(real_gold_frames["fct_sendout_daily"]["date"].max())
    points = trained.forecast.points
    assert len(points) == 30
    assert list(points["step"]) == list(range(1, 31))
    assert pd.Timestamp(points["target_date"].iloc[0]) == last + pd.Timedelta(days=1)
    assert pd.Timestamp(points["target_date"].iloc[-1]) == last + pd.Timedelta(days=30)


def test_forecast_intervals_nest_around_the_point(trained):
    p = trained.forecast.points
    assert (p["lower_95"] <= p["lower_80"]).all() and (p["lower_80"] < p["point"]).all()
    assert (p["point"] < p["upper_80"]).all() and (p["upper_80"] <= p["upper_95"]).all()
    assert (p["point"] > 0).all()


def test_the_forecast_uses_no_weather_from_after_the_as_of_day(trained, sendout, weather):
    """The gold weather runs past the as-of day; a forecast made that day cannot have seen it."""
    seen_then = weather["hdd65"][: sendout[:"2026-08-31"].index[-1]]
    assert weather.index[-1] > seen_then.index[-1] == pd.Timestamp("2026-08-31")
    without_the_future = build_forecast(sendout[:"2026-08-31"], seen_then)
    pd.testing.assert_frame_equal(trained.forecast.points, without_the_future.points)


def test_drift_psi_flags_a_summer_with_no_heating_days(trained, weather):
    """The last 90 days before the as-of date had no heating degree days; earlier years had one in six."""
    last_90 = weather["hdd65"][:"2026-08-31"].iloc[-90:]
    assert last_90.sum() == 0
    assert trained.forecast.drift_psi == pytest.approx(hdd_drift_psi(weather["hdd65"][:"2026-08-31"]))
    assert trained.forecast.drift_psi > 0.25  # the usual "significant shift" threshold


def test_a_shifted_distribution_would_register_as_drift():
    rng = np.random.default_rng(3)
    assert psi(rng.normal(10, 5, 3000), rng.normal(10, 5, 90)) < 0.25
    assert psi(rng.normal(10, 5, 3000), rng.normal(25, 5, 90)) > 1.0


def test_the_backtest_artifact_holds_every_model_and_horizon(trained):
    assert len(trained.forecast.backtest) == 12
    assert trained.forecast.champion in set(trained.forecast.backtest["model"])


def test_scenarios_are_monthly_demand_for_the_plan_year_per_weather_year(scenario_runs):
    scenarios = scenario_runs["base"]
    assert scenarios.months == scenario_runs["months"]
    assert scenarios.months[0] > scenario_runs["as_of"]
    assert scenarios.residential_mmcf.shape == (30, 12) == scenarios.commercial_mmcf.shape
    assert scenarios.weather_years == tuple(range(1996, 2026))


def test_shifting_every_weather_year_5f_colder_raises_plan_year_demand_and_5f_warmer_lowers_it(scenario_runs):
    total = {k: scenario_runs[k].total_mmcf.sum() for k in ("base", "colder", "warmer")}
    print("\nplan-year mean demand per scenario, MMcf:", {k: round(float(v) / 30) for k, v in total.items()})
    assert total["colder"] > total["base"] > total["warmer"]
    # every scenario moves the same way, not just their sum
    assert (scenario_runs["colder"].total_mmcf.sum(axis=1) > scenario_runs["warmer"].total_mmcf.sum(axis=1)).all()


def test_train_and_scenarios_run_within_the_time_budget(trained, scenario_runs):
    total = trained.seconds + scenario_runs["seconds"]
    print(f"\ntrain {trained.seconds:.1f}s + scenarios {scenario_runs['seconds']:.1f}s = {total:.1f}s")
    assert total < TIME_BUDGET_SECONDS
