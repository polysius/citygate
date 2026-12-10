"""Split the gap between forecast and actual gas revenue into named components.

Ported from forecast-to-decision. Revenue is deliveries times the price paid by each sector.
The forecast is the normal-weather forecast at a budget price. The actual is what was
delivered at the price that was charged. The gap is moved from forecast to actual in four
steps, and each step changes one thing, so the four effects add up exactly to the total:

1. Weather: use the weather that happened instead of normal weather. The result is
   the weather adjusted forecast.
2. Volume: move total deliveries from the weather adjusted forecast to what was
   actually delivered, keeping the sector split of the weather adjusted forecast.
3. Mix: move from that sector split to the actual split between residential and
   commercial. The two sectors pay different prices, so the split matters.
4. Price: charge the prices that were actually charged.

Volume is whatever total demand differs from the weather adjusted forecast. It holds
both genuine changes in demand and the regression's own error, which this data cannot
tell apart. Positive means actual is above forecast.
"""

import numpy as np
import pandas as pd

from citygate.decision import demand_model

SECTORS = ("residential", "commercial")

# MMcf times $/Mcf is thousands of dollars, so divide by 1000 for millions.
MMCF_PRICE_TO_MUSD = 1 / 1000
MONTHS_PER_PERIOD = 3
COMPONENTS = ("weather", "volume", "mix", "price")
MONTHS_PER_GAS_YEAR = 12
GAS_YEAR_FIRST_MONTH = 9  # September


def frozen_budget_prices(
    price_history: pd.DataFrame, months: pd.DatetimeIndex, origin: pd.Timestamp
) -> pd.DataFrame:
    """A fixed budget price: the last twelve months known at the forecast origin.

    Each month in `months` is priced at the same calendar month within the twelve
    months ending at `origin`, which is all the price information a forecast made at
    `origin` could have used.
    """
    last_year = price_history.loc[origin - pd.DateOffset(months=11) : origin]
    by_calendar_month = last_year.set_index(last_year.index.month)
    frozen = by_calendar_month.loc[months.month]
    frozen.index = months
    return frozen


def _require_matching_finite_inputs(frames: dict[str, pd.DataFrame]) -> None:
    """The effects only add up to the total if every input covers the same months and sectors."""
    reference_name, reference = next(iter(frames.items()))
    for name, frame in frames.items():
        if not (frame.index.equals(reference.index) and list(frame.columns) == list(SECTORS)):
            raise ValueError(
                f"{name} must have the sector columns {list(SECTORS)} and the same months "
                f"as {reference_name}"
            )
        if frame.isna().any().any():
            raise ValueError(f"{name} has missing values")


def decompose_revenue_variance(
    forecast: pd.DataFrame,
    weather_adjusted_forecast: pd.DataFrame,
    actual: pd.DataFrame,
    forecast_price: pd.DataFrame,
    actual_price: pd.DataFrame,
) -> pd.DataFrame:
    """One row per month with the revenue effects in millions of dollars.

    Every frame has one column per sector, in `SECTORS`, indexed by month. Volumes
    are MMcf and prices are $/Mcf. The result has forecast and actual revenue, the
    four effects, and their sum, which equals actual minus forecast.
    """
    _require_matching_finite_inputs(
        {
            "forecast": forecast,
            "weather_adjusted_forecast": weather_adjusted_forecast,
            "actual": actual,
            "forecast_price": forecast_price,
            "actual_price": actual_price,
        }
    )
    forecast_volume = weather_adjusted_forecast.sum(axis=1)
    actual_volume = actual.sum(axis=1)
    if (forecast_volume <= 0).any() or (actual_volume <= 0).any():
        raise ValueError("Total volume must be positive in every month to compute sector shares")
    forecast_share = weather_adjusted_forecast.div(forecast_volume, axis=0)
    actual_share = actual.div(actual_volume, axis=0)

    weather = ((weather_adjusted_forecast - forecast) * forecast_price).sum(axis=1)
    forecast_mix_price = (forecast_share * forecast_price).sum(axis=1)
    volume = (actual_volume - forecast_volume) * forecast_mix_price
    mix = actual_volume * ((actual_share - forecast_share) * forecast_price).sum(axis=1)
    price = (actual * (actual_price - forecast_price)).sum(axis=1)

    table = pd.DataFrame(
        {
            "forecast_revenue": (forecast * forecast_price).sum(axis=1),
            "actual_revenue": (actual * actual_price).sum(axis=1),
            "weather": weather,
            "volume": volume,
            "mix": mix,
            "price": price,
        }
    )
    table = table * MMCF_PRICE_TO_MUSD
    table["total_variance"] = table["actual_revenue"] - table["forecast_revenue"]
    table["explained"] = table[list(COMPONENTS)].sum(axis=1)
    return table


def volume_variance(
    forecast: pd.DataFrame, weather_adjusted_forecast: pd.DataFrame, actual: pd.DataFrame
) -> pd.DataFrame:
    """Total deliveries (MMcf) and how much of the gap weather explains."""
    table = pd.DataFrame(
        {
            "forecast_mmcf": forecast.sum(axis=1),
            "actual_mmcf": actual.sum(axis=1),
            "weather_mmcf": (weather_adjusted_forecast - forecast).sum(axis=1),
        }
    )
    table["other_mmcf"] = table["actual_mmcf"] - table["forecast_mmcf"] - table["weather_mmcf"]
    return table


def sum_by_period(monthly: pd.DataFrame, months_per_period: int = MONTHS_PER_PERIOD) -> pd.DataFrame:
    """Add up consecutive blocks of months, labelled by their first and last month.

    The effects are additive, so a period's effects are the sum of its months'.
    """
    if len(monthly) % months_per_period:
        raise ValueError(f"{len(monthly)} months do not fill whole periods of {months_per_period}")
    block = np.arange(len(monthly)) // months_per_period
    periods = monthly.groupby(block).sum()
    first = monthly.index.to_series().groupby(block).first()
    last = monthly.index.to_series().groupby(block).last()
    periods.index = [f"{start:%Y-%m} to {end:%Y-%m}" for start, end in zip(first, last, strict=True)]
    periods.index.name = "period"
    return periods


# --- The last complete gas year ---------------------------------------------------------------


def last_complete_gas_year(complete_months: pd.DatetimeIndex) -> pd.Timestamp:
    """The first month (a September) of the latest gas year with all twelve months in `complete_months`."""
    months = set(complete_months)
    for end in sorted(complete_months, reverse=True):
        if end.month != GAS_YEAR_FIRST_MONTH - 1:
            continue
        start = end - pd.DateOffset(months=MONTHS_PER_GAS_YEAR - 1)
        if all(m in months for m in pd.date_range(start, end, freq="MS")):
            return start
    raise ValueError("No complete gas year (September to August) in the data")


def explain_last_gas_year(monthly: pd.DataFrame) -> pd.DataFrame:
    """Revenue variance of the last complete gas year, one row per month, in millions of dollars.

    `monthly` is indexed by month start and holds hdd, days_in_month, the two sector volumes
    (`<sector>_mmcf`) and the two sector prices (`<sector>_price`). Only months with every
    value present count. Months before the gas year train the regression.
    """
    usable = monthly.dropna()
    year_start = last_complete_gas_year(usable.index)
    year_months = pd.date_range(year_start, periods=MONTHS_PER_GAS_YEAR, freq="MS")
    train = demand_model.add_lagged_weather(monthly.loc[monthly.index < year_start])
    future = monthly.loc[year_months]

    normal, weather_adjusted = {}, {}
    for sector in SECTORS:
        spec = demand_model.choose_spec(train, sector)
        normal[sector] = demand_model.normal_weather_forecast(train, future, sector, spec)
        weather_adjusted[sector] = demand_model.weather_adjusted_forecast(train, future, sector, spec)

    price_history = monthly[[f"{s}_price" for s in SECTORS]].set_axis(list(SECTORS), axis=1)
    origin = year_start - pd.DateOffset(months=1)
    return decompose_revenue_variance(
        forecast=pd.DataFrame(normal),
        weather_adjusted_forecast=pd.DataFrame(weather_adjusted),
        actual=future[[f"{s}_mmcf" for s in SECTORS]].set_axis(list(SECTORS), axis=1),
        forecast_price=frozen_budget_prices(price_history, year_months, origin),
        actual_price=price_history.loc[year_months],
    )


def monthly_table(weather_daily: pd.DataFrame, gas_monthly: pd.DataFrame) -> pd.DataFrame:
    """Gas deliveries and prices by month with that month's heating degree days.

    Months whose weather is missing for some days are dropped, because partial HDD would bias the fit.
    """
    weather = weather_daily.assign(month=pd.to_datetime(weather_daily["date"]).dt.to_period("M").dt.to_timestamp())
    by_month = weather.groupby("month").agg(hdd=("hdd65", "sum"), days=("date", "size"))
    by_month = by_month[by_month["days"] == by_month.index.days_in_month]

    gas = gas_monthly.assign(month=pd.to_datetime(gas_monthly["month"])).set_index("month")
    columns = [f"{s}_mmcf" for s in SECTORS] + [f"{s}_price" for s in SECTORS]
    table = gas[columns].join(by_month[["hdd"]], how="inner")
    table["days_in_month"] = table.index.days_in_month
    return table
