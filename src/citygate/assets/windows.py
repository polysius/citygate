"""Turn per-turbine sensor histories into fixed-length windows."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from citygate.assets.data import CYCLE_COLUMN, UNIT_COLUMN


def _windows_for_unit(readings: np.ndarray, window_length: int) -> np.ndarray:
    """Return one window ending at every cycle of a single turbine.

    Cycles earlier than ``window_length`` have a short history. The first reading is repeated at
    the front so those cycles still get a full window, and units shorter than the window can be
    scored too.
    """
    front_padding = np.repeat(readings[:1], window_length - 1, axis=0)
    padded = np.concatenate([front_padding, readings])
    windows = sliding_window_view(padded, window_length, axis=0)  # (cycles, sensors, window)
    return windows.transpose(0, 2, 1)


def make_training_windows(
    frame: pd.DataFrame, sensors: list[str], window_length: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Windows ending at every cycle, with the RUL target and the unit of each window."""
    ordered = frame.sort_values([UNIT_COLUMN, CYCLE_COLUMN])
    windows, targets, units = [], [], []
    for unit, turbine in ordered.groupby(UNIT_COLUMN):
        windows.append(_windows_for_unit(turbine[sensors].to_numpy(), window_length))
        targets.append(turbine["rul"].to_numpy())
        units.append(np.full(len(turbine), unit))
    return np.concatenate(windows), np.concatenate(targets), np.concatenate(units)


def make_last_windows(
    frame: pd.DataFrame, sensors: list[str], window_length: int
) -> tuple[np.ndarray, np.ndarray]:
    """One window per turbine, ending at its final cycle. This is what scoring a fleet uses."""
    ordered = frame.sort_values([UNIT_COLUMN, CYCLE_COLUMN])
    windows, units = [], []
    for unit, turbine in ordered.groupby(UNIT_COLUMN):
        windows.append(_windows_for_unit(turbine[sensors].to_numpy(), window_length)[-1])
        units.append(unit)
    return np.stack(windows), np.array(units)
