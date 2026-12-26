"""Daily series the forecasters work on, built from the gold tables.

Send-out is the observed series. Weather is a second series, and may reach beyond the last send-out
day. A forecast drops what it could not have known and fills those days with day-of-year normals.

Send-out is derived from monthly totals: a month's total is spread over its days by each day's share
of the month's HDD (``world.sendout``). A day's send-out therefore depends on the weather of its whole
month, and is known only once that month is over (``sendout_known_through``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SECTORS = ("residential", "commercial")
NORMAL_SMOOTHING_DAYS = 7


def sendout_by_sector(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows of (date, sector, mmcf) -> one column per sector, indexed by day."""
    table = rows.pivot(index="date", columns="sector", values="mmcf")[list(SECTORS)]
    table.index = pd.DatetimeIndex(pd.to_datetime(table.index), name="date")
    table = table.sort_index().asfreq("D")
    if table.isna().any().any():
        raise ValueError("daily send-out has missing days")
    return table


def total_sendout(by_sector: pd.DataFrame) -> pd.Series:
    return by_sector.sum(axis=1).rename("sendout_mmcf")


def weather_daily(rows: pd.DataFrame) -> pd.DataFrame:
    """Rows of (date, tavg_f, hdd65, ...) -> those two columns indexed by day."""
    weather = rows[["tavg_f", "hdd65"]].set_index(pd.DatetimeIndex(pd.to_datetime(rows["date"]), name="date"))
    weather = weather.sort_index().asfreq("D")
    if weather.isna().any().any():
        raise ValueError("daily weather has missing days")
    return weather.astype(float)


def normal_hdd_by_day_of_year(hdd: pd.Series) -> pd.Series:
    """Mean HDD for each calendar day (1..366), smoothed around the year so leap days are not noisy."""
    by_day = hdd.groupby(hdd.index.day_of_year).mean().reindex(range(1, 367))
    padded = pd.concat([by_day.iloc[-NORMAL_SMOOTHING_DAYS:], by_day, by_day.iloc[:NORMAL_SMOOTHING_DAYS]])
    smooth = padded.rolling(2 * NORMAL_SMOOTHING_DAYS + 1, center=True, min_periods=1).mean()
    return smooth.iloc[NORMAL_SMOOTHING_DAYS:-NORMAL_SMOOTHING_DAYS].set_axis(by_day.index)


def known_weather(hdd: pd.Series, through: pd.Timestamp) -> pd.Series:
    """``hdd`` extended to ``through`` with day-of-year normals wherever the observed weather ends."""
    if through <= hdd.index[-1]:
        return hdd
    normals = normal_hdd_by_day_of_year(hdd)
    future = pd.date_range(hdd.index[-1] + pd.Timedelta(days=1), through, freq="D")
    filled = pd.Series(normals.loc[future.day_of_year].to_numpy(), index=future, name=hdd.name)
    return pd.concat([hdd, filled])


def sendout_known_through(origins: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """For each origin, the last day of send-out that uses no weather after the origin.

    That is the latest month end on or before the origin.
    """
    return origins.where(origins.is_month_end, origins - pd.offsets.MonthEnd())


def calendar_features(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Day of week, month, seasonal phase and a linear trend in years since 2000."""
    phase = 2 * np.pi * dates.day_of_year.to_numpy() / 365.25
    return pd.DataFrame(
        {
            "dow": dates.day_of_week.to_numpy(),
            "month": dates.month.to_numpy(),
            "season_sin": np.sin(phase),
            "season_cos": np.cos(phase),
            "trend_years": (dates - pd.Timestamp("2000-01-01")).days.to_numpy() / 365.25,
        },
        index=dates,
    )
