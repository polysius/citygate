"""Input drift: PSI of the latest heating season's weather against earlier heating seasons."""

from __future__ import annotations

import numpy as np
import pandas as pd

HEATING_MONTHS = (10, 11, 12, 1, 2, 3, 4)  # October to April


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


def complete_heating_seasons(hdd: pd.Series) -> list[pd.Series]:
    """Daily HDD of each heating season with no missing day, oldest first."""
    winter = hdd[hdd.index.month.isin(HEATING_MONTHS)]
    start_year = winter.index.year - (winter.index.month < HEATING_MONTHS[0])
    seasons = []
    for year, days in winter.groupby(start_year):
        season_length = len(pd.date_range(f"{year}-10-01", f"{year + 1}-04-30"))
        if days.count() == season_length:
            seasons.append(days)
    return seasons


def hdd_drift_psi(hdd: pd.Series) -> float:
    """PSI of the latest complete heating season's HDD against all earlier complete ones.

    Summer is left out on purpose. Most summer days have no heating degree days, so the quantile bins
    collapse to "none" and "some", and a summer with no cool days then reads as a large shift although it
    moves almost no gas demand. A part season is left out too, because it would score the calendar.
    """
    seasons = complete_heating_seasons(hdd)
    if len(seasons) < 2:
        raise ValueError(f"HDD drift needs two complete heating seasons, got {len(seasons)}")
    *earlier, latest = seasons
    return psi(pd.concat(earlier).to_numpy(), latest.to_numpy())
