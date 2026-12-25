import numpy as np
import pandas as pd
import pytest

from citygate.assets import health, nodes, synth
from citygate.assets.baselines import GRADIENT_BOOSTING, LINEAR
from citygate.assets.faults import FAULT_TYPES, inject_fault
from citygate.assets.preprocess import RUL_CAP, add_capped_rul
from citygate.assets.windows import make_training_windows
from citygate.core.contracts import AssetHealth
from citygate.core.plan import as_of
from citygate.core.settings import DEFAULT_SEED, Settings
from citygate.graph.model import NodeRegistry
from citygate.graph.testing import run_node
from citygate.world.fleet import compressor_unit_ids


def scored(frame: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    return frame.merge(truth, left_on="asset_id", right_on="unit_id")


def test_gradient_boosting_beats_linear_regression_on_held_out_rmse(trained):
    rmse = trained.metrics.set_index("model")["rmse"]

    assert rmse[GRADIENT_BOOSTING] < rmse[LINEAR]


def test_gradient_boosting_also_wins_on_the_nasa_score(trained):
    nasa = trained.metrics.set_index("model")["nasa_score"]

    assert nasa[GRADIENT_BOOSTING] < nasa[LINEAR]


def test_predicted_remaining_life_follows_the_truth_for_the_current_fleet(trained, current, written_fleet):
    _, truth = written_fleet

    result = scored(health.predict_health(trained, current), truth)

    capped_truth = result["true_rul_cycles"].clip(upper=RUL_CAP)
    error = (result["predicted_rul_cycles"] - capped_truth).abs()
    naive_error = (capped_truth.mean() - capped_truth).abs()  # predicting the fleet average for every unit
    assert error.mean() < 0.4 * naive_error.mean()
    assert result["predicted_rul_cycles"].corr(capped_truth, method="spearman") > 0.9
    assert result["predicted_rul_cycles"].between(0, RUL_CAP).all()


def test_the_unit_nearest_failure_is_predicted_nearest_failure(trained, current, written_fleet):
    _, truth = written_fleet

    result = scored(health.predict_health(trained, current), truth)

    soonest = result.loc[result["true_rul_cycles"].idxmin(), "asset_id"]
    assert result.loc[result["predicted_rul_cycles"].idxmin(), "asset_id"] == soonest


@pytest.fixture(scope="module")
def unseen_healthy_windows(trained) -> np.ndarray:
    """Healthy windows of turbines that neither trained the models nor set the alert threshold."""
    model = synth.SensorModel.draw(np.random.default_rng([DEFAULT_SEED, 0]))  # the written fleet's sensors
    rng = np.random.default_rng([DEFAULT_SEED, 99])
    life = int(synth.HISTORY_LIFE_MEAN)
    fleet = pd.concat(
        [synth.simulate_turbine(model, rng, life, life, f"N{n:03d}", "history") for n in range(100)]
    )
    labelled = add_capped_rul(trained.normaliser.transform(fleet))
    windows, rul, _ = make_training_windows(labelled, trained.sensors, health.WINDOW_LENGTH)
    return windows[rul >= RUL_CAP]


def test_the_alert_threshold_holds_the_stated_false_alarm_rate_on_unseen_turbines(trained, unseen_healthy_windows):
    scores = trained.detector.score(unseen_healthy_windows)

    assert (scores > trained.alert_threshold).mean() == pytest.approx(health.FALSE_ALARM_RATE, abs=0.015)


@pytest.mark.parametrize("fault_type", FAULT_TYPES)
def test_injected_faults_are_flagged_above_the_false_alarm_rate(trained, unseen_healthy_windows, fault_type):
    healthy = unseen_healthy_windows
    faulted = inject_fault(healthy, fault_type, np.random.default_rng(1))

    flagged = (trained.detector.score(faulted) > trained.alert_threshold).mean()

    # An isolation forest sees a single faulty sensor weakly (sensor-edge-ai measured recall of 4 to 13 percent
    # at a 5 percent false alarm rate), so the claim is only that it beats the false-alarm rate, and scores higher.
    assert flagged > health.FALSE_ALARM_RATE
    assert trained.detector.score(faulted).mean() > trained.detector.score(healthy).mean()


def test_spikes_and_drifts_are_flagged_at_well_over_the_false_alarm_rate(trained, unseen_healthy_windows):
    for fault_type in ("spike", "drift"):
        faulted = inject_fault(unseen_healthy_windows, fault_type, np.random.default_rng(1))

        flagged = (trained.detector.score(faulted) > trained.alert_threshold).mean()

        assert flagged > 1.5 * health.FALSE_ALARM_RATE


def test_the_unit_with_a_sensor_fault_raises_an_alert_and_the_far_from_due_healthy_ones_do_not(trained, current):
    plan = synth.plan_current_fleet(Settings.from_env().seed, compressor_unit_ids())
    result = health.predict_health(trained, current).set_index("asset_id")

    faulty = next(u for u in plan if u.has_fault)
    assert result.loc[faulty.unit_id, "is_alert"]
    far_from_due = [u.unit_id for u in plan if u.true_rul_cycles > 200]
    assert not result.loc[far_from_due, "is_alert"].all()


def test_training_is_deterministic(history):
    first = health.train_health(history, seed=3)
    second = health.train_health(history, seed=3)

    assert first.metrics.equals(second.metrics)
    assert first.alert_threshold == second.alert_threshold


# --- the node --------------------------------------------------------------------------------


def health_description():
    registry = NodeRegistry()
    nodes.register(registry)
    return registry.find("assets.health")


def test_the_health_node_sets_an_asset_health_with_one_row_per_compressor_unit(sensor_gold):
    outputs = run_node(health_description(), sensor_gold)

    result = outputs["health"]
    assert isinstance(result, AssetHealth)
    assert result.as_of == as_of(sensor_gold.warehouse)
    assert sorted(result.frame["asset_id"]) == sorted(compressor_unit_ids())
    assert set(result.metrics["model"]) == {LINEAR, GRADIENT_BOOSTING}
    assert sensor_gold.warehouse.has_table("art_asset_health")


def test_degrading_a_units_readings_shortens_its_predicted_life(sensor_gold, written_fleet):
    readings, truth = written_fleet
    baseline = run_node(health_description(), sensor_gold)["health"].frame.set_index("asset_id")
    far = truth.loc[truth["true_rul_cycles"].idxmax(), "unit_id"]
    near = truth.loc[truth["true_rul_cycles"].idxmin(), "unit_id"]

    # Give the far-from-due unit the end-of-life telemetry of the unit nearest failure, same cycle count.
    swapped = readings.copy()
    sensors = [c for c in readings.columns if c.startswith(("s_", "setting_"))]
    far_rows = (swapped["unit_id"] == far).to_numpy()
    donor = swapped.loc[swapped["unit_id"] == near, sensors].to_numpy()
    n = far_rows.sum()
    padded = np.vstack([np.repeat(donor[:1], max(n - len(donor), 0), axis=0), donor])[-n:]
    swapped.loc[far_rows, sensors] = padded
    sensor_gold.warehouse.replace("fct_sensor_readings", swapped.assign(source="synthetic"))

    perturbed = run_node(health_description(), sensor_gold)["health"].frame.set_index("asset_id")

    assert baseline.loc[far, "predicted_rul_cycles"] > 100
    assert perturbed.loc[far, "predicted_rul_cycles"] < baseline.loc[far, "predicted_rul_cycles"] - 50
