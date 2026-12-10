"""Point and interval metrics. MASE against the seasonal-naive scale is the headline."""

from __future__ import annotations

import numpy as np


def mase_scale(y_train: np.ndarray, seasonal_period: int) -> float:
    """In-sample MAE of the seasonal-naive forecast: the MASE denominator."""
    scale = float(np.mean(np.abs(y_train[seasonal_period:] - y_train[:-seasonal_period])))
    if scale < 1e-10:
        raise ValueError("MASE denominator is near zero: the training series has no seasonal variation")
    return scale


def mase(y_true: np.ndarray, y_pred: np.ndarray, scale: float) -> float:
    """Mean absolute scaled error; below 1 beats the in-sample seasonal naive."""
    return float(np.mean(np.abs(y_true - y_pred)) / scale)


def interval_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of actuals inside ``[lower, upper]``."""
    return float(np.mean((y_true >= lower) & (y_true <= upper)))
