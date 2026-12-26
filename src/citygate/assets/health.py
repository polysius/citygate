"""Train on run-to-failure history, then predict remaining life and score anomalies for a fleet.

The pipeline is sensor-edge-ai's: normalise per operating condition, cut windows, summarise them
into features, fit a linear baseline and gradient boosting on a capped RUL target, and fit an
isolation forest on healthy windows. Honest evaluation is kept: turbines are split by unit, so no
turbine is in both training and evaluation. The scaler, the sensor choice and the models are fitted on
the training units only. The alert threshold is the one thing fitted on the held-out units: it is a
quantile of the scores of their healthy windows, which the forest was not grown on. The false-alarm
rate holds on those windows by construction, so it has to be checked on other turbines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from citygate.assets.baselines import GRADIENT_BOOSTING, LINEAR, make_baselines
from citygate.assets.data import CYCLE_COLUMN, N_OPERATING_CONDITIONS, UNIT_COLUMN, split_units
from citygate.assets.detectors import IsolationForestDetector
from citygate.assets.features import summarise_windows
from citygate.assets.metrics import nasa_score, rmse
from citygate.assets.preprocess import (
    RUL_CAP,
    OperatingConditionNormaliser,
    add_capped_rul,
    select_informative_sensors,
)
from citygate.assets.windows import make_last_windows, make_training_windows

WINDOW_LENGTH = 30
HELD_OUT_FRACTION = 0.25
# An alert is a window whose anomaly score exceeds what this share of healthy held-out windows reach.
FALSE_ALARM_RATE = 0.05

# Held-out turbines are cut off like the current fleet: a few seeded cut points each, between
# these remaining lives, with at least a window's worth of history before the cut.
EVAL_RUL_RANGE = (10, 250)
EVAL_CUTS_PER_UNIT = 8
MIN_OBSERVED_CYCLES = WINDOW_LENGTH


@dataclass(frozen=True)
class TrainedHealth:
    normaliser: OperatingConditionNormaliser
    sensors: list[str]
    rul_models: dict
    detector: IsolationForestDetector
    alert_threshold: float
    metrics: pd.DataFrame


def train_health(history: pd.DataFrame, seed: int) -> TrainedHealth:
    """Fit the RUL models and the detector on ``history`` and score them on held-out units."""
    train_units, held_out_units = split_units(history[UNIT_COLUMN].to_numpy(), HELD_OUT_FRACTION, seed)
    train = history[history[UNIT_COLUMN].isin(train_units)]
    held_out = history[history[UNIT_COLUMN].isin(held_out_units)]

    normaliser = OperatingConditionNormaliser(N_OPERATING_CONDITIONS, seed).fit(train)
    normalised_train = normaliser.transform(train)
    sensors = select_informative_sensors(normalised_train)

    train_windows, train_rul, _ = make_training_windows(add_capped_rul(normalised_train), sensors, WINDOW_LENGTH)
    rul_models = make_baselines(seed)
    train_features = summarise_windows(train_windows)
    for model in rul_models.values():
        model.fit(train_features, train_rul)

    held_windows, held_rul, held_true_rul, held_units = _windows_with_true_rul(normaliser, held_out, sensors)
    cut_rows = _truncated_rows(held_units, held_true_rul, np.random.default_rng(seed))
    metrics = _score_rul_models(rul_models, held_windows[cut_rows], held_rul[cut_rows])

    healthy = train_windows[train_rul >= RUL_CAP]
    detector = IsolationForestDetector(seed).fit(healthy)
    held_out_healthy = held_windows[held_rul >= RUL_CAP]
    threshold = float(np.quantile(detector.score(held_out_healthy), 1.0 - FALSE_ALARM_RATE))

    return TrainedHealth(normaliser, sensors, rul_models, detector, threshold, metrics)


def predict_health(
    trained: TrainedHealth, current: pd.DataFrame, rul_model: str = GRADIENT_BOOSTING
) -> pd.DataFrame:
    """Predicted remaining life, anomaly score and alert flag for each unit of ``current``."""
    normalised = trained.normaliser.transform(current)
    windows, units = make_last_windows(normalised, trained.sensors, WINDOW_LENGTH)
    predicted = _predict_rul(trained.rul_models[rul_model], windows)
    scores = trained.detector.score(windows)
    return pd.DataFrame({
        "asset_id": units,
        "predicted_rul_cycles": predicted,
        "anomaly_score": scores,
        "is_alert": scores > trained.alert_threshold,
    })


def assess_health(history: pd.DataFrame, current: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ``AssetHealth`` frame and metrics for the current fleet."""
    trained = train_health(history, seed)
    return predict_health(trained, current), trained.metrics


def _predict_rul(model, windows: np.ndarray) -> np.ndarray:
    return np.clip(model.predict(summarise_windows(windows)), 0, RUL_CAP)


def _windows_with_true_rul(
    normaliser: OperatingConditionNormaliser, frame: pd.DataFrame, sensors: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Windows ending at every cycle, with the capped target, the true RUL and the unit of each."""
    labelled = add_capped_rul(normaliser.transform(frame))
    windows, capped, units = make_training_windows(labelled, sensors, WINDOW_LENGTH)
    ordered = labelled.sort_values([UNIT_COLUMN, CYCLE_COLUMN])
    last_cycle = ordered.groupby(UNIT_COLUMN)[CYCLE_COLUMN].transform("max")
    true_rul = (last_cycle - ordered[CYCLE_COLUMN]).to_numpy()
    return windows, capped, true_rul, units


def _truncated_rows(units: np.ndarray, true_rul: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row numbers of a few random cut points per unit, where the remaining life is in the eval range."""
    low, high = EVAL_RUL_RANGE
    cycle_in_unit = pd.Series(units).groupby(units).cumcount().to_numpy() + 1
    eligible = (true_rul >= low) & (true_rul <= high) & (cycle_in_unit >= MIN_OBSERVED_CYCLES)
    rows = []
    for unit in np.unique(units):
        candidates = np.flatnonzero(eligible & (units == unit))
        rows.extend(rng.choice(candidates, size=min(EVAL_CUTS_PER_UNIT, len(candidates)), replace=False))
    return np.sort(np.array(rows))


def _score_rul_models(rul_models: dict, windows: np.ndarray, capped_true_rul: np.ndarray) -> pd.DataFrame:
    """RMSE and NASA score against the capped true RUL, which is what the models are trained to predict."""
    rows = []
    for name, model in rul_models.items():
        predicted = _predict_rul(model, windows)
        rows.append({"model": name, "rmse": rmse(capped_true_rul, predicted),
                     "nasa_score": nasa_score(capped_true_rul, predicted)})
    return pd.DataFrame(rows)


__all__ = ["FALSE_ALARM_RATE", "GRADIENT_BOOSTING", "LINEAR", "TrainedHealth", "assess_health",
           "predict_health", "train_health"]
