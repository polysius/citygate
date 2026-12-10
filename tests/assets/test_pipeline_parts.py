"""Tests ported from sensor-edge-ai for the pieces of the health pipeline: preprocessing, windows,
features, metrics and fault injection. Where the originals used a small test fleet, these use the
synthetic world's turbine generator."""

import numpy as np
import pandas as pd
import pytest

from citygate.assets.data import SENSOR_COLUMNS, split_units
from citygate.assets.faults import DRIFT_SIZE, SPIKE_CYCLES, SPIKE_SIZE, inject_fault
from citygate.assets.features import summarise_windows
from citygate.assets.metrics import nasa_score, rmse
from citygate.assets.preprocess import (
    RUL_CAP,
    OperatingConditionNormaliser,
    add_capped_rul,
    select_informative_sensors,
)
from citygate.assets.synth import CONSTANT_CHANNELS, N_OPERATING_CONDITIONS
from citygate.assets.windows import make_last_windows, make_training_windows
from tests.assets.fleets import run_to_failure_fleet

CONDITIONS = N_OPERATING_CONDITIONS


# --- preprocess ---------------------------------------------------------------------------------


def test_normaliser_uses_only_training_statistics():
    train = run_to_failure_fleet(10, seed=0)
    shifted = run_to_failure_fleet(5, seed=1)
    shifted[SENSOR_COLUMNS] = shifted[SENSOR_COLUMNS] + 1000.0

    normaliser = OperatingConditionNormaliser(n_conditions=CONDITIONS).fit(train)
    means_after_fit = normaliser.means_.copy()
    transformed = normaliser.transform(shifted)

    assert np.array_equal(normaliser.means_, means_after_fit)
    # Shifted data stays far from zero because it is not re-centred on its own mean.
    assert transformed["s_2"].mean() > 100


def test_normaliser_centres_every_condition_separately():
    train = run_to_failure_fleet(30, seed=0)
    normaliser = OperatingConditionNormaliser(n_conditions=CONDITIONS).fit(train)

    normalised = normaliser.transform(train)

    condition = normaliser._assign_conditions(train)
    # s_9 shifts with the operating condition, so a per-condition fit leaves each condition at mean 0, std 1.
    assert normalised["s_9"].groupby(condition).mean().abs().max() < 1e-6
    assert (abs(normalised["s_9"].groupby(condition).std() - 1) < 1e-2).all()


def test_global_normalisation_leaves_condition_shift_in_the_data():
    train = run_to_failure_fleet(30, seed=0)
    per_condition = OperatingConditionNormaliser(n_conditions=CONDITIONS).fit(train)
    global_fit = OperatingConditionNormaliser(n_conditions=1).fit(train)
    condition = per_condition._assign_conditions(train)

    def largest_condition_mean(normaliser):
        return normaliser.transform(train)["s_9"].groupby(condition).mean().abs().max()

    assert largest_condition_mean(per_condition) < 1e-6
    assert largest_condition_mean(global_fit) > 0.5


def test_constant_sensors_are_dropped_from_the_data_not_a_fixed_list():
    # A large fleet makes the computed std of a constant column rounding noise, not zero.
    train = run_to_failure_fleet(60, seed=0)

    normalised = OperatingConditionNormaliser(n_conditions=CONDITIONS).fit(train).transform(train)
    sensors = select_informative_sensors(normalised)

    constant = {SENSOR_COLUMNS[i] for i in CONSTANT_CHANNELS}
    assert not constant & set(sensors)
    assert len(sensors) == len(SENSOR_COLUMNS) - len(constant)


def test_rul_counts_down_to_zero_and_is_capped():
    frame = run_to_failure_fleet(3, seed=0, life_range=(150, 200))

    labelled = add_capped_rul(frame, cap=RUL_CAP)

    for _, turbine in labelled.groupby("unit_id"):
        assert turbine["rul"].iloc[-1] == 0
        assert turbine["rul"].max() == RUL_CAP
        assert turbine["rul"].iloc[0] == RUL_CAP  # turbines here last longer than the cap
        assert turbine["rul"].is_monotonic_decreasing


def test_units_are_split_whole_with_no_unit_on_both_sides():
    units = np.repeat(np.arange(40), 5)

    train, val = split_units(units, val_fraction=0.25, seed=3)

    assert not set(train) & set(val)
    assert len(val) == 10 and len(train) == 30


# --- windows ------------------------------------------------------------------------------------


def turbine_frame(unit: str, n_cycles: int) -> pd.DataFrame:
    return pd.DataFrame({
        "unit_id": unit,
        "cycle": np.arange(1, n_cycles + 1),
        "s_2": np.arange(1, n_cycles + 1, dtype=float),
        "rul": np.arange(n_cycles, 0, -1),
    })


def test_training_windows_end_at_every_cycle():
    frame = pd.concat([turbine_frame("a", 10), turbine_frame("b", 6)])

    windows, targets, units = make_training_windows(frame, ["s_2"], window_length=4)

    assert windows.shape == (16, 4, 1)
    assert len(targets) == len(units) == 16
    # The window for cycle 8 of the first unit holds cycles 5 to 8.
    assert windows[7, :, 0].tolist() == [5, 6, 7, 8]
    assert targets[7] == 3


def test_early_cycles_are_padded_with_the_first_reading():
    windows, _, _ = make_training_windows(turbine_frame("a", 10), ["s_2"], window_length=4)

    assert windows[0, :, 0].tolist() == [1, 1, 1, 1]
    assert windows[1, :, 0].tolist() == [1, 1, 1, 2]


def test_last_window_scores_a_turbine_shorter_than_the_window():
    frame = pd.concat([turbine_frame("a", 3), turbine_frame("b", 50)])

    windows, units = make_last_windows(frame, ["s_2"], window_length=30)

    assert windows.shape == (2, 30, 1)
    assert units.tolist() == ["a", "b"]
    assert windows[0, -3:, 0].tolist() == [1, 2, 3]
    assert (windows[0, :-3, 0] == 1).all()
    assert windows[1, -1, 0] == 50


def test_windows_do_not_mix_turbines():
    frame = pd.concat([turbine_frame("a", 5), turbine_frame("b", 5)])
    frame.loc[frame["unit_id"] == "b", "s_2"] += 100

    windows, _, _ = make_training_windows(frame, ["s_2"], window_length=4)

    assert windows[:5].max() < 100  # no window of the first unit reaches into the second
    assert windows[5:].min() > 100


# --- features and metrics -----------------------------------------------------------------------


def test_summary_features_of_a_linear_ramp():
    ramp = np.arange(10, dtype=float).reshape(1, 10, 1) * 2  # rises by 2 per cycle

    mean, std, slope, last = summarise_windows(ramp)[0]

    assert mean == pytest.approx(9.0)
    assert std == pytest.approx(np.arange(10).std() * 2)
    assert slope == pytest.approx(2.0)
    assert last == 18.0


def test_summary_features_have_four_columns_per_sensor():
    windows = np.random.default_rng(0).normal(size=(7, 30, 5))

    assert summarise_windows(windows).shape == (7, 20)


def test_rmse():
    assert rmse(np.array([10.0, 20.0]), np.array([13.0, 16.0])) == pytest.approx(np.sqrt((9 + 16) / 2))


def test_nasa_score_is_zero_for_a_perfect_prediction():
    assert nasa_score(np.array([50.0]), np.array([50.0])) == 0.0


def test_nasa_score_values_for_an_early_and_a_late_prediction():
    early = nasa_score(np.array([100.0]), np.array([90.0]))
    late = nasa_score(np.array([100.0]), np.array([110.0]))

    assert early == pytest.approx(np.exp(10 / 13) - 1)
    assert late == pytest.approx(np.exp(10 / 10) - 1)
    assert late > early  # a failure nobody saw coming costs more than an early overhaul


def test_nasa_score_sums_over_units():
    true = np.array([100.0, 100.0])
    predicted = np.array([90.0, 110.0])

    assert nasa_score(true, predicted) == pytest.approx(np.exp(10 / 13) - 1 + np.exp(1) - 1)


# --- faults -------------------------------------------------------------------------------------

N_WINDOWS, WINDOW, N_SENSORS = 50, 12, 6


@pytest.fixture
def healthy():
    return np.random.default_rng(0).normal(size=(N_WINDOWS, WINDOW, N_SENSORS))


def changed_sensors(original, faulted):
    """For each window, the sensors whose values differ."""
    return [np.flatnonzero((original[i] != faulted[i]).any(axis=0)) for i in range(len(original))]


def test_input_is_not_modified_by_fault_injection(healthy):
    before = healthy.copy()

    inject_fault(healthy, "spike", np.random.default_rng(1))

    assert np.array_equal(healthy, before)


@pytest.mark.parametrize("fault_type", ["spike", "drift"])
def test_additive_faults_touch_exactly_one_sensor(healthy, fault_type):
    faulted = inject_fault(healthy, fault_type, np.random.default_rng(1))

    assert all(len(sensors) == 1 for sensors in changed_sensors(healthy, faulted))


def test_spike_shifts_only_the_last_cycles_by_the_spike_size(healthy):
    faulted = inject_fault(healthy, "spike", np.random.default_rng(1))

    for window_diff, sensors in zip(faulted - healthy, changed_sensors(healthy, faulted), strict=True):
        column = window_diff[:, sensors[0]]
        assert np.allclose(np.abs(column[-SPIKE_CYCLES:]), SPIKE_SIZE)
        assert np.allclose(column[:-SPIKE_CYCLES], 0)


def test_drift_ramps_from_zero_to_the_drift_size(healthy):
    faulted = inject_fault(healthy, "drift", np.random.default_rng(1))

    for window_diff, sensors in zip(faulted - healthy, changed_sensors(healthy, faulted), strict=True):
        column = window_diff[:, sensors[0]]
        assert column[0] == pytest.approx(0)
        assert abs(column[-1]) == pytest.approx(DRIFT_SIZE)
        assert np.all(np.diff(np.abs(column)) > 0)


def test_stuck_sensor_is_frozen_at_its_first_reading(healthy):
    faulted = inject_fault(healthy, "stuck", np.random.default_rng(1))

    frozen_sensors = [np.flatnonzero(np.ptp(window, axis=0) == 0) for window in faulted]
    assert all(len(sensors) == 1 for sensors in frozen_sensors)
    for original, window, sensors in zip(healthy, faulted, frozen_sensors, strict=True):
        assert window[0, sensors[0]] == original[0, sensors[0]]


def test_same_seed_gives_the_same_faults(healthy):
    first = inject_fault(healthy, "drift", np.random.default_rng(3))
    second = inject_fault(healthy, "drift", np.random.default_rng(3))

    assert np.array_equal(first, second)


def test_unknown_fault_type_is_rejected(healthy):
    with pytest.raises(ValueError, match="Unknown fault type"):
        inject_fault(healthy, "melt", np.random.default_rng(0))
