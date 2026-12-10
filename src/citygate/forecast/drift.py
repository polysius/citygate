"""Input drift: PSI of recent weather against the weather the models trained on."""

from __future__ import annotations

import numpy as np
import pandas as pd

DRIFT_WINDOW_DAYS = 90
SEASON_MATCH_DAYS = 7


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index with quantile bins of the reference distribution."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("PSI needs non-empty reference and current samples")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(ref, edges)[0] / len(ref)
    q = np.histogram(cur, edges)[0] / len(cur)
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def hdd_drift_psi(hdd: pd.Series, window_days: int = DRIFT_WINDOW_DAYS) -> float:
    """PSI of the last ``window_days`` of HDD against the same season in all earlier years.

    The reference is matched by day of year. Comparing a summer window to a whole-year reference
    would score the season, not drift.
    """
    current = hdd.iloc[-window_days:]
    earlier = hdd.iloc[:-window_days]
    wanted = np.unique(
        (current.index.day_of_year.to_numpy()[:, None] + np.arange(-SEASON_MATCH_DAYS, SEASON_MATCH_DAYS + 1)) % 366
    )
    same_season = earlier[np.isin(earlier.index.day_of_year % 366, wanted)]
    return psi(same_season.to_numpy(), current.to_numpy())
