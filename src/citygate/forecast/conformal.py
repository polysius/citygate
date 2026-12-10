"""Split-conformal prediction intervals, one half-width per step ahead.

Absolute residuals on a calibration span the model never trained on give, for each step ``k`` and
level ``1 - alpha``, the half-width: the ``ceil((n + 1)(1 - alpha))``-th smallest ``|residual_k|``.
The finite-sample guarantee assumes exchangeable residuals; daily demand is not exchangeable, so
coverage is measured in the backtest rather than assumed.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def conformal_halfwidths(abs_residuals: np.ndarray, levels: Sequence[float]) -> dict[float, np.ndarray]:
    """``(n, H)`` absolute residuals -> ``{level: [q_1 .. q_H]}``."""
    residuals = np.asarray(abs_residuals, dtype=float)
    if residuals.ndim != 2 or len(residuals) == 0:
        raise ValueError(f"need a non-empty (n, H) residual matrix, got {residuals.shape}")
    n = len(residuals)
    ordered = np.sort(residuals, axis=0)
    halfwidths = {}
    for level in levels:
        if not 0 < level < 1:
            raise ValueError(f"level must be in (0, 1), got {level}")
        rank = min(math.ceil((n + 1) * level), n)  # a tiny n cannot reach the guarantee, so clamp
        halfwidths[level] = ordered[rank - 1]
    return halfwidths
