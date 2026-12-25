"""Column layout of the turbine telemetry (the NASA C-MAPSS layout), its time scale and unit-level splits.

Time scale: one operating cycle is one dispatch run of a compressor turbine, taken to last four days.
C-MAPSS counts life in cycles and says nothing about calendar time, so this mapping is the twin's own
assumption. With it the RUL cap of 125 cycles is 500 days, so the model can date the end of life of any
turbine that fails inside the plan year.
"""

from __future__ import annotations

import numpy as np

from citygate.core.catalog import SENSOR_CHANNELS, SENSOR_SETTINGS

SETTING_COLUMNS = list(SENSOR_SETTINGS)
SENSOR_COLUMNS = list(SENSOR_CHANNELS)
UNIT_COLUMN = "unit_id"
CYCLE_COLUMN = "cycle"

# The synthetic turbines run at six operating conditions, like C-MAPSS subsets FD002 and FD004.
N_OPERATING_CONDITIONS = 6

# Calendar days that one operating cycle stands for. Capacity planning dates failures with it.
DAYS_PER_CYCLE = 4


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
