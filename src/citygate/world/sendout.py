"""Daily send-out derived from real monthly deliveries and real daily weather.

EIA publishes Massachusetts deliveries by month. A gas utility plans and forecasts by
day, so citygate spreads each month's real total over its days. A day's share is
proportional to ``base + HDD``, where ``base`` is the sector's weather-independent load
expressed in heating degree days. ``base`` comes from a least-squares fit of monthly
totals on days-in-month and monthly HDD, so a summer month (few HDD) still spreads
evenly, and a winter month puts more gas on its cold days.

Each month's ``base`` is fitted on that month and the months before it, never later ones,
so a forecast made at a month end sees send-out that no later data has moved.

Every derived day sums back to the published month exactly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SECTORS = ("residential", "commercial")
HDD_BASE_F = 65.0
# The earliest months share one fit over this many months, so no month's base rests on a handful of points.
MIN_FIT_MONTHS = 24


def weather_with_hdd(weather: pd.DataFrame) -> pd.DataFrame:
    """Add tavg_f and hdd65 to rows of (date, tmax_f, tmin_f)."""
    out = weather.copy()
    out["date"] = pd.to_datetime(out["date"])
    out["tavg_f"] = (out["tmax_f"] + out["tmin_f"]) / 2.0
    out["hdd65"] = (HDD_BASE_F - out["tavg_f"]).clip(lower=0.0)
    return out


def base_load_in_hdd(monthly_total: pd.Series, days: pd.Series, monthly_hdd: pd.Series) -> float:
    """Fit total = a * days + b * HDD and return a / b, the daily base load in HDD units."""
    design = np.column_stack([days.to_numpy(float), monthly_hdd.to_numpy(float)])
    (a, b), *_ = np.linalg.lstsq(design, monthly_total.to_numpy(float), rcond=None)
    if b <= 0:
        raise ValueError("monthly demand does not rise with heating degree days")
    return max(float(a / b), 0.0)


def expanding_base_loads(monthly_total: pd.Series, days: pd.Series, monthly_hdd: pd.Series) -> np.ndarray:
    """Each month's base load, fitted on that month and every earlier one (months in date order)."""
    n_months = len(monthly_total)
    bases = []
    for month in range(n_months):
        end = min(n_months, max(month + 1, MIN_FIT_MONTHS))
        bases.append(base_load_in_hdd(monthly_total.iloc[:end], days.iloc[:end], monthly_hdd.iloc[:end]))
    return np.array(bases)


def disaggregate(gas_monthly: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Rows of (date, sector, mmcf) for every day of every month both inputs cover."""
    days = weather_with_hdd(weather)[["date", "hdd65"]]
    days["month"] = days["date"].dt.to_period("M").dt.to_timestamp()

    gas = gas_monthly.copy()
    gas["month"] = pd.to_datetime(gas["month"])
    covered = days.groupby("month").agg(n_days=("date", "size"), hdd=("hdd65", "sum"))
    covered = covered[covered["n_days"] == covered.index.days_in_month]  # whole months only
    gas = gas.merge(covered, left_on="month", right_index=True).sort_values("month", ignore_index=True)

    frames = []
    for sector in SECTORS:
        base = gas[["month"]].assign(base=expanding_base_loads(gas[f"{sector}_mmcf"], gas["n_days"], gas["hdd"]))
        weights = days.merge(gas[["month", f"{sector}_mmcf"]], on="month").merge(base, on="month")
        weights["weight"] = weights["base"] + weights["hdd65"]
        share = weights["weight"] / weights.groupby("month")["weight"].transform("sum")
        frames.append(pd.DataFrame({
            "date": weights["date"],
            "sector": sector,
            "mmcf": share * weights[f"{sector}_mmcf"],
        }))
    return pd.concat(frames, ignore_index=True).sort_values(["sector", "date"], ignore_index=True)
