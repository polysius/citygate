"""Per-operating-condition normalisation, sensor selection and the RUL target."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from citygate.assets.data import CYCLE_COLUMN, SENSOR_COLUMNS, SETTING_COLUMNS, UNIT_COLUMN

# Below this standard deviation after normalisation a sensor carries no signal.
MIN_SENSOR_STD = 1e-6

# Early in a turbine's life degradation is not visible, so the RUL target stays flat at this cap.
RUL_CAP = 125


class OperatingConditionNormaliser:
    """Standardise each sensor separately within every operating condition.

    Sensor readings shift with load and ambient conditions, so a global z-score would mix those
    shifts into the degradation signal. The conditions are found by clustering the three
    operating settings. Everything is fitted on training data only and then applied unchanged
    to validation and test data.
    """

    def __init__(self, n_conditions: int, seed: int = 0):
        self.n_conditions = n_conditions
        self.seed = seed
        self._clusterer: KMeans | None = None
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None

    def fit(self, train: pd.DataFrame) -> OperatingConditionNormaliser:
        if self.n_conditions > 1:
            self._clusterer = KMeans(self.n_conditions, n_init=10, random_state=self.seed)
            self._clusterer.fit(train[SETTING_COLUMNS].to_numpy())
        conditions = self._assign_conditions(train)
        sensors = train[SENSOR_COLUMNS].to_numpy()
        self.means_ = np.zeros((self.n_conditions, len(SENSOR_COLUMNS)))
        self.stds_ = np.ones((self.n_conditions, len(SENSOR_COLUMNS)))
        for condition in range(self.n_conditions):
            rows = sensors[conditions == condition]
            if len(rows) == 0:
                continue
            self.means_[condition] = rows.mean(axis=0)
            std = rows.std(axis=0)
            # A sensor with a single raw value has zero range. Its computed std can be
            # rounding noise around 1e-11, which would blow the column up to -1, 0 or 1,
            # so test the range and divide by 1 to keep the column at 0.
            is_constant = np.ptp(rows, axis=0) == 0
            self.stds_[condition] = np.where(is_constant, 1.0, std)
        return self

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        if self.means_ is None or self.stds_ is None:
            raise RuntimeError("Call fit before transform")
        conditions = self._assign_conditions(frame)
        normalised = frame.copy()
        sensors = frame[SENSOR_COLUMNS].to_numpy()
        normalised[SENSOR_COLUMNS] = (sensors - self.means_[conditions]) / self.stds_[conditions]
        return normalised

    def _assign_conditions(self, frame: pd.DataFrame) -> np.ndarray:
        if self._clusterer is None:
            return np.zeros(len(frame), dtype=int)
        return self._clusterer.predict(frame[SETTING_COLUMNS].to_numpy())


def select_informative_sensors(normalised_train: pd.DataFrame) -> list[str]:
    """Keep sensors that still vary after normalisation.

    The choice is made from the data, because the set of constant sensors differs between fleets.
    """
    spread = normalised_train[SENSOR_COLUMNS].std()
    return [sensor for sensor in SENSOR_COLUMNS if spread[sensor] > MIN_SENSOR_STD]


def add_capped_rul(frame: pd.DataFrame, cap: int = RUL_CAP) -> pd.DataFrame:
    """Add a piecewise linear RUL target to run-to-failure data: flat at ``cap``, then falling to 0."""
    last_cycle = frame.groupby(UNIT_COLUMN)[CYCLE_COLUMN].transform("max")
    labelled = frame.copy()
    labelled["rul"] = (last_cycle - frame[CYCLE_COLUMN]).clip(upper=cap)
    return labelled
