"""Turn expected program enrolments into the residential gas demand they remove.

Assumptions, all of them:

1. Only residential customers count. The program shows each one outside the holdout their top 3 recommended
   offers once, so their expected extra enrolments are the sum of ``enroll_probability`` over those offers.
   The holdout the lift is measured against is kept in the plan year too, so it adds nothing.
   ``uptake_scale`` multiplies it (a what-if knob, 1.0 = as measured).
2. ``enroll_probability`` counts only enrolments that showing the offer causes. Enrolments that would happen
   anyway are part of the demand history already, so turning the programs off (``uptake_scale`` 0) removes
   nothing.
3. The customer sample is scaled to the population by the latest residential customer count in
   ``dim_customer_counts`` divided by the sample's residential customer count.
4. Offers go out evenly over the plan year, so enrolments arrive evenly over the twelve plan months.
5. An enrolment saves its offer's ``annual_therm_savings`` per year from its enrolment month on. The month
   of enrolment counts in full.
6. A year's savings are spread over the twelve plan months in proportion to normal-year heating degree
   days (the mean monthly HDD over the years in ``fct_weather_daily`` that have the whole month).
   Every offer is treated as heating-driven, including water heaters and audits.
7. 1 MMcf = 10,370 therms.
8. Savings last the whole plan year and do not decay.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from citygate.core.contracts import MONTHS_PER_PLAN
from citygate.recsys.domain import RESIDENTIAL, in_holdout

THERMS_PER_MMCF = 10_370.0
TOP_OFFERS = 3


def normal_year_hdd(weather: pd.DataFrame) -> np.ndarray:
    """Mean heating degree days for calendar months 1..12, from days of complete months only."""
    days = pd.to_datetime(weather["date"])
    frame = pd.DataFrame({"year": days.dt.year, "month": days.dt.month, "hdd": weather["hdd65"].to_numpy(float),
                          "days": days.dt.days_in_month})
    monthly = frame.groupby(["year", "month"]).agg(hdd=("hdd", "sum"), seen=("hdd", "size"), days=("days", "first"))
    complete = monthly[monthly["seen"] == monthly["days"]]
    return complete.groupby("month")["hdd"].mean().reindex(range(1, 13)).to_numpy()


def hdd_weights(months: tuple[date, ...], normal_hdd: np.ndarray) -> np.ndarray:
    """Each plan month's share of a year's heating-driven savings; sums to 1."""
    hdd = np.array([normal_hdd[m.month - 1] for m in months])
    return hdd / hdd.sum()


def offered_customers(customers: pd.DataFrame) -> pd.Series:
    """Ids of the residential customers who are shown offers: everyone outside the holdout."""
    residential = customers.loc[customers["segment"] == RESIDENTIAL, "customer_id"]
    return residential[~in_holdout(residential)]


def shown_offers(recommendations: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    """The recommendations the program acts on: each offered customer's top offers."""
    is_top = recommendations["rank"] <= TOP_OFFERS
    return recommendations[is_top & recommendations["customer_id"].isin(offered_customers(customers))]


def expected_enrolments(
    recommendations: pd.DataFrame, customers: pd.DataFrame, offers: pd.DataFrame, uptake_scale: float
) -> pd.DataFrame:
    """Sample-level expected enrolments and annual therms saved per offer category.

    Returns columns offer_category, enrollments, annual_therms.
    """
    offer_columns = offers[["offer_id", "category", "annual_therm_savings"]]
    top = shown_offers(recommendations, customers).merge(offer_columns, on="offer_id")
    top = top.assign(
        enrollments=top["enroll_probability"] * uptake_scale,
        annual_therms=top["enroll_probability"] * uptake_scale * top["annual_therm_savings"],
    )
    return (top.groupby("category")[["enrollments", "annual_therms"]].sum().rename_axis("offer_category").reset_index())


def demand_reduction(
    by_category: pd.DataFrame, population_scale: float, months: tuple[date, ...], weights: np.ndarray
) -> tuple[np.ndarray, pd.DataFrame]:
    """Monthly reduction in MMcf, and detail rows (month, offer_category, expected_enrollments, reduction_mmcf)."""
    arrivals = np.full(MONTHS_PER_PLAN, 1.0 / MONTHS_PER_PLAN)
    in_force = np.cumsum(arrivals)  # share of a category's enrolments active in each month
    rows = []
    for category in by_category.itertuples():
        enrollments = category.enrollments * population_scale
        annual_therms = category.annual_therms * population_scale
        reduction = annual_therms * in_force * weights / THERMS_PER_MMCF
        for m, month in enumerate(months):
            rows.append({"month": month, "offer_category": category.offer_category,
                         "expected_enrollments": enrollments * arrivals[m], "reduction_mmcf": reduction[m]})
    detail = pd.DataFrame(rows, columns=["month", "offer_category", "expected_enrollments", "reduction_mmcf"])
    totals = detail.groupby("month")["reduction_mmcf"].sum().reindex(list(months)).fillna(0.0)
    return totals.to_numpy(), detail
