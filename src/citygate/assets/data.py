"""Column layout of the turbine telemetry (the NASA C-MAPSS layout) and unit-level splits."""

from __future__ import annotations

import numpy as np

from citygate.core.catalog import SENSOR_CHANNELS, SENSOR_SETTINGS

SETTING_COLUMNS = list(SENSOR_SETTINGS)
SENSOR_COLUMNS = list(SENSOR_CHANNELS)
UNIT_COLUMN = "unit_id"
CYCLE_COLUMN = "cycle"

# The synthetic turbines run at six operating conditions, like C-MAPSS subsets FD002 and FD004.
N_OPERATING_CONDITIONS = 6

# One operating cycle is one day of service. Capacity planning relies on this (see capacity.py).
CYCLES_PER_DAY = 1


def split_units(units: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split turbine units into train and validation sets.

    Splitting by unit keeps every cycle of a turbine on one side, so no turbine
    leaks from training into validation.
    """
    units = np.unique(units)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(units)
    n_val = max(1, round(len(units) * val_fraction))
    return np.sort(shuffled[n_val:]), np.sort(shuffled[:n_val])
