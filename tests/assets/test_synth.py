import hashlib

import numpy as np
import pandas as pd
import pytest

from citygate.assets import synth
from citygate.assets.data import DAYS_PER_CYCLE, SENSOR_COLUMNS
from citygate.core.catalog import SOURCES_BY_NAME
from citygate.core.plan import plan_year
from citygate.core.settings import Settings
from citygate.world.fleet import compressor_unit_ids


def test_files_have_exactly_the_catalog_columns(written_fleet):
    readings, truth = written_fleet

    assert list(readings.columns) == list(SOURCES_BY_NAME["sensor_readings"].columns)
    assert list(truth.columns) == list(SOURCES_BY_NAME["sensor_truth"].columns)


def test_history_is_about_a_hundred_turbines_run_to_failure(history):
    assert history["unit_id"].nunique() == synth.N_HISTORY_UNITS
    lives = history.groupby("unit_id")["cycle"].max()
    assert lives.between(synth.MIN_LIFE, synth.MAX_LIFE).all()
    assert abs(lives.mean() - synth.HISTORY_LIFE_MEAN) < 15


def test_history_visits_every_operating_condition(history):
    # setting_1 (altitude) differs between all six conditions.
    assert history["setting_1"].round().nunique() == synth.N_OPERATING_CONDITIONS


def test_current_fleet_is_one_turbine_per_compressor_unit(current, written_fleet):
    _, truth = written_fleet

    assert sorted(current["unit_id"].unique()) == sorted(compressor_unit_ids())
    assert sorted(truth["unit_id"]) == sorted(compressor_unit_ids())


def test_true_remaining_life_spans_ten_to_two_fifty_cycles(written_fleet):
    _, truth = written_fleet
    rul = truth["true_rul_cycles"]

    assert rul.min() <= 25 and rul.max() >= 230
    assert rul.between(*synth.CURRENT_RUL_RANGE).all()


def test_at_least_one_unit_is_due_inside_the_first_quarter_of_the_plan_year(written_fleet, real_gold):
    _, truth = written_fleet
    plan_months = plan_year(real_gold)
    first_quarter_days = (plan_months[3] - plan_months[0]).days

    assert (truth["true_rul_cycles"] * DAYS_PER_CYCLE <= first_quarter_days).any()


def test_some_units_fail_inside_the_plan_year_and_others_after_it(written_fleet):
    _, truth = written_fleet
    days_left = truth["true_rul_cycles"] * DAYS_PER_CYCLE

    assert (days_left <= 365).sum() >= 3
    assert (days_left > 365).sum() >= 3


def test_exactly_one_current_unit_is_planned_to_carry_a_sensor_fault():
    plan = synth.plan_current_fleet(Settings.from_env().seed, compressor_unit_ids())

    faulty = [u for u in plan if u.has_fault]

    assert len(faulty) == 1
    assert faulty[0].true_rul_cycles >= synth.FAULT_MIN_RUL  # so its alert is not mistaken for wear


def test_the_injected_drift_ramps_only_the_fault_channels_over_the_last_cycles():
    model = synth.SensorModel.draw(np.random.default_rng(0))
    turbine = synth.simulate_turbine(
        model, np.random.default_rng(1), life=200, n_observed=100, unit_id="x", fleet="current"
    )

    drifted = synth.inject_sensor_drift(turbine, model)

    difference = (drifted[SENSOR_COLUMNS] - turbine[SENSOR_COLUMNS]).to_numpy()
    changed_channels = set(np.flatnonzero(np.abs(difference).max(axis=0) > 0))
    assert changed_channels == set(synth.FAULT_CHANNELS)
    assert np.abs(difference[: -synth.FAULT_CYCLES]).max() == 0
    for channel in synth.FAULT_CHANNELS:
        assert difference[-1, channel] == pytest.approx(synth.FAULT_DRIFT_SIGMAS * model.noise_sd[channel])


def test_the_cut_off_matches_the_true_remaining_life(current, written_fleet):
    _, truth = written_fleet
    plan = {u.unit_id: u for u in synth.plan_current_fleet(Settings.from_env().seed, compressor_unit_ids())}

    for row in truth.itertuples():
        observed = (current["unit_id"] == row.unit_id).sum()
        assert plan[row.unit_id].life - observed == row.true_rul_cycles


def test_the_same_seed_writes_the_same_bytes(tmp_path):
    def digest(folder, seed):
        paths = synth.generate(Settings(data_dir=folder, seed=seed))
        return [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]

    assert digest(tmp_path / "a", 7) == digest(tmp_path / "b", 7)
    assert digest(tmp_path / "c", 8) != digest(tmp_path / "a", 7)


def test_constant_sensors_never_move_within_an_operating_condition(history):
    unit = history[history["unit_id"] == "H001"]
    condition = unit["setting_1"].round()

    for channel in synth.CONSTANT_CHANNELS:
        assert (unit[f"s_{channel + 1}"].groupby(condition).nunique() == 1).all()


def test_sensor_readings_are_not_missing(written_fleet):
    readings, _ = written_fleet

    assert not readings.isna().any().any()
    assert isinstance(readings, pd.DataFrame)
