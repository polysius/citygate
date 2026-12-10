"""The ground the utility's assets stand on.

The service territory is 80 km east to west and 50 km north to south, with the sea
to the west of x = 0. Elevation rises inland, with two hills and a low estuary that
runs in from the coast near y = 20 km. The asset fleet takes its site elevations from
this function and the flood solver takes its bed, so both always agree.
"""

from __future__ import annotations

import numpy as np

WIDTH_KM = 80.0
HEIGHT_KM = 50.0


def _bump(x: np.ndarray, y: np.ndarray, cx: float, cy: float, height: float, radius: float) -> np.ndarray:
    return height * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * radius**2))


def elevation_m(x_km: np.ndarray | float, y_km: np.ndarray | float) -> np.ndarray:
    """Ground height above mean sea level in metres. Negative values are under water at rest."""
    x = np.asarray(x_km, dtype=float)
    y = np.asarray(y_km, dtype=float)
    inland_slope = 0.45 * x + 0.8
    hills = _bump(x, y, 55.0, 30.0, 18.0, 12.0) + _bump(x, y, 30.0, 10.0, 10.0, 8.0)
    estuary = -2.5 * np.exp(-((y - 20.0) ** 2) / (2 * 3.0**2)) * np.exp(-x / 12.0)
    return inland_slope + hills + estuary
