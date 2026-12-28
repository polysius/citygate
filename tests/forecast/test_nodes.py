"""The two graph nodes on the real gold tables, and the questions a user would ask of their output."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from citygate.core.plan import as_of, plan_year
from citygate.core.run import RunContext
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.decision.planning import HOLDOUT_FOLDS
from citygate.forecast.drift import complete_heating_seasons, hdd_drift_psi
from citygate.forecast.train import build_forecast
from citygate.graph.testing import run_node
from tests.timing import stopwatch

# Training and the unshifted scenarios took 29 s of CPU together when this budget was set; about 3 times that.
CPU_BUDGET_SECONDS = 85


@pytest.fixture(scope="module")
def scenario_runs(trained, nodes, lakehouse, real_gold_frames, tmp_path_factory):
    """forecast.scenarios run with no shift, 5F colder and 5F warmer, and the CPU seconds the unshifted run took."""
    with Warehouse() as warehouse:
        for table, frame in real_gold_frames.items():
            warehouse.replace(table, frame)
        run = RunContext(Settings(data_dir=tmp_path_factory.mktemp("scn")), warehouse, run_id="scn", graph_name="test")
        run.start()
        runs = {}
        for label, shift in (("base", 0.0), ("colder", -5.0), ("warmer", 5.0)):
            with stopwatch() as timing:
                out = run_node(
                    nodes.find("forecast.scenarios"), run,
                    inputs={"forecast": trained.forecast, "lakehouse": lakehouse, "temperature_shift_f": shift},
                )
            runs[label] = out["scenarios"]
            if label == "base":
                runs["cpu_seconds"] = timing.cpu_seconds
        runs["months"] = plan_year(warehouse)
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


def test_drift_compares_the_last_complete_winter_and_finds_it_ordinary(trained, weather):
    """The 90 days before the as-of date had no HDD, which says nothing about heating demand."""
    seen = weather["hdd65"][:"2026-08-31"]
    last_winter = complete_heating_seasons(seen)[-1]
    assert (last_winter.index[0], last_winter.index[-1]) == (pd.Timestamp("2025-10-01"), pd.Timestamp("2026-04-30"))
    assert seen.iloc[-90:].sum() == 0
    assert trained.forecast.drift_psi == pytest.approx(hdd_drift_psi(seen))
    assert trained.forecast.drift_psi < 0.1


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
    total = trained.cpu_seconds + scenario_runs["cpu_seconds"]
    print(f"\nCPU: train {trained.cpu_seconds:.1f}s + scenarios {scenario_runs['cpu_seconds']:.1f}s = {total:.1f}s")
    assert total < CPU_BUDGET_SECONDS


def _run_scenarios(trained, nodes, lakehouse, real_gold_frames, data_dir, **inputs):
    with Warehouse() as warehouse:
        for table, frame in real_gold_frames.items():
            warehouse.replace(table, frame)
        run = RunContext(Settings(data_dir=data_dir), warehouse, run_id="window", graph_name="test")
        run.start()
        node = nodes.find("forecast.scenarios")
        inputs = {"forecast": trained.forecast, "lakehouse": lakehouse, **inputs}
        return run_node(node, run, inputs=inputs)["scenarios"]


def test_a_shorter_weather_window_replays_only_the_latest_years(
    scenario_runs, trained, nodes, lakehouse, real_gold_frames, tmp_path
):
    shorter = _run_scenarios(trained, nodes, lakehouse, real_gold_frames, tmp_path, weather_year_count=15)

    assert shorter.weather_years == tuple(range(2011, 2026))
    np.testing.assert_allclose(shorter.total_mmcf, scenario_runs["base"].total_mmcf[-15:])
    assert shorter.reference.weather_years == scenario_runs["base"].weather_years
    np.testing.assert_allclose(shorter.reference.total_mmcf, scenario_runs["base"].total_mmcf)
    assert scenario_runs["base"].reference is None


def test_a_weather_window_with_fewer_years_than_held_out_folds_is_refused(
    trained, nodes, lakehouse, real_gold_frames, tmp_path
):
    with pytest.raises(ValueError, match="weather_year_count must be at least 10"):
        _run_scenarios(trained, nodes, lakehouse, real_gold_frames, tmp_path, weather_year_count=HOLDOUT_FOLDS - 1)


def test_trended_weather_years_are_compared_with_the_default_window_as_recorded(
    scenario_runs, trained, nodes, lakehouse, real_gold_frames, tmp_path
):
    trended = _run_scenarios(trained, nodes, lakehouse, real_gold_frames, tmp_path, trend_weather_years=True)
    recorded = scenario_runs["base"]

    assert recorded.trend_f_per_year is None
    assert recorded.tables()["art_demand_scenarios"]["trend_f_per_year"].isna().all()
    assert trended.trend_f_per_year > 0
    assert trended.weather_years == recorded.weather_years
    assert trended.total_mmcf.mean() < recorded.total_mmcf.mean()
    assert trended.reference.trend_f_per_year is None
    np.testing.assert_allclose(trended.reference.total_mmcf, recorded.total_mmcf)
