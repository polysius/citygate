"""The normal-weather demand regression the variance report uses as its forecast.

Ported from forecast-to-decision's model.py, keeping the part the variance needs. Each
sector is modelled as

    deliveries = b0 + b1 * HDD + b2 * HDD(previous month) + b3 * days in month
                 [+ one effect per calendar month]

The previous month's HDD captures billing lag: some deliveries are recorded when meters are
read, a few weeks after the gas was burned. Two choices are made by validation inside the
training period, never on the year being explained: the first year of training data (annual
deliveries grew before about 2013 and were flat after) and whether month effects are included.

Left out of the port: Newey-West standard errors (they change inference, not the forecast),
the holdout split and the seasonal-naive baseline (the variance report has no holdout), and
the HDD base-temperature search (the warehouse holds HDD at 65F only).
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

NORMAL_WINDOW_YEARS = 30
VALIDATION_MONTHS = 36
START_YEARS = (1989, 2000, 2008, 2013)


@dataclass(frozen=True)
class Spec:
    start_year: int
    month_effects: bool


CANDIDATE_SPECS = [Spec(year, effects) for year in START_YEARS for effects in (False, True)]


def add_lagged_weather(table: pd.DataFrame) -> pd.DataFrame:
    """Add last month's HDD; the first month has no lag and is dropped.

    Later code shifts by rows, so a gap in the months would silently misalign them.
    Fail loudly instead.
    """
    expected = pd.date_range(table.index[0], table.index[-1], freq="MS")
    if not table.index.equals(expected):
        missing = expected.difference(table.index)
        raise ValueError(f"Monthly table has gaps: {[f'{m:%Y-%m}' for m in missing]}")
    table = table.copy()
    table["hdd_lag1"] = table["hdd"].shift(1)
    return table.dropna(subset=["hdd_lag1"])


def design_matrix(table: pd.DataFrame, spec: Spec) -> pd.DataFrame:
    """The regression inputs for each month, including the constant."""
    design = table[["hdd", "hdd_lag1", "days_in_month"]].astype(float).copy()
    if spec.month_effects:
        for month in range(2, 13):  # January is the reference month
            design[f"month_{month}"] = (table.index.month == month).astype(float)
    design.insert(0, "const", 1.0)
    return design


def fit_sector_model(train: pd.DataFrame, sector: str, spec: Spec) -> pd.Series:
    """Least squares coefficients for one sector, fitted from the spec's start year."""
    window = train[train.index >= f"{spec.start_year}-01-01"]
    design = design_matrix(window, spec)
    coefficients, *_ = np.linalg.lstsq(design.to_numpy(), window[f"{sector}_mmcf"].to_numpy(float), rcond=None)
    return pd.Series(coefficients, index=design.columns)


def predict(coefficients: pd.Series, table: pd.DataFrame, spec: Spec) -> pd.Series:
    return design_matrix(table, spec) @ coefficients


def normal_hdd_by_month(train: pd.DataFrame, years: int = NORMAL_WINDOW_YEARS) -> pd.Series:
    """Average HDD for each calendar month over the last `years` years of training data."""
    recent = train[train.index > train.index[-1] - pd.DateOffset(years=years)]
    return recent.groupby(recent.index.month)["hdd"].mean()


def with_normal_weather(train: pd.DataFrame, future: pd.DataFrame, normals: pd.Series) -> pd.DataFrame:
    """Copy the future rows, replacing actual HDD with the normal for each month.

    This is what a forecaster knows at the forecast origin: the calendar is known, the
    weather is not. The first future month's lag uses the last observed training month.
    """
    scenario = future.copy()
    scenario["hdd"] = scenario.index.month.map(normals)
    scenario["hdd_lag1"] = scenario["hdd"].shift(1)
    scenario.iloc[0, scenario.columns.get_loc("hdd_lag1")] = train["hdd"].iloc[-1]
    return scenario


def weather_adjusted_forecast(train: pd.DataFrame, future: pd.DataFrame, sector: str, spec: Spec) -> pd.Series:
    """Fit on `train`, then forecast `future` with the weather that actually happened."""
    previous_hdd = pd.concat([train["hdd"].iloc[[-1]], future["hdd"].iloc[:-1]]).to_numpy()
    actual_weather = future.assign(hdd_lag1=previous_hdd)
    return predict(fit_sector_model(train, sector, spec), actual_weather, spec)


def normal_weather_forecast(train: pd.DataFrame, future: pd.DataFrame, sector: str, spec: Spec) -> pd.Series:
    """Fit on `train`, then forecast `future` assuming normal weather."""
    scenario = with_normal_weather(train, future, normal_hdd_by_month(train))
    return predict(fit_sector_model(train, sector, spec), scenario, spec)


def mape_percent(actual: pd.Series, forecast: pd.Series) -> float:
    return float(((actual - forecast).abs() / actual).mean() * 100)


def choose_spec(train: pd.DataFrame, sector: str) -> Spec:
    """Pick the candidate with the lowest normal-weather error on the last months of `train`."""
    fit_part, validation = train.iloc[:-VALIDATION_MONTHS], train.iloc[-VALIDATION_MONTHS:]
    scores = {
        spec: mape_percent(validation[f"{sector}_mmcf"], normal_weather_forecast(fit_part, validation, sector, spec))
        for spec in CANDIDATE_SPECS
    }
    return min(scores, key=scores.get)
