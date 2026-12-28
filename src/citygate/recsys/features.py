"""Features for candidate (user, item) pairs, computed from interaction history only.

Ported from two-stage-recsys src/ranking/features.rs, which has 18 features. This keeps a readable
subset: the retriever ranks and scores, user and item statistics, and the gap features between them,
and adds customer and offer attributes with pair features that say how well an offer suits a customer
(heating fit, savings relative to usage, payback and affordability).

``history`` is every interaction the system could have seen when making the recommendation: train
for the validation window, train plus validation for the test window. Nothing from the window being
predicted is used, so a feature cannot leak the label.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from citygate.recsys.candidates import CandidateFrame
from citygate.recsys.domain import (
    CATEGORY_NAMES,
    COMMERCIAL,
    ENGAGED_RATING,
    HEATING_SYSTEMS,
    INCOME_BUDGET_USD,
    INCOME_TIERS,
    PRICE_PER_THERM_USD,
    heating_fit,
)
from citygate.recsys.table import MS_PER_DAY

RECENT_WINDOW_DAYS = 90.0

# A column belongs to the group named by its prefix.
GROUPS = {"retriever": ("rank_", "score_"), "user": ("user_",), "item": ("item_",), "pair": ("pair_",)}


def _days_before(reference: float, timestamp: pd.Series) -> pd.Series:
    return (reference - timestamp) / MS_PER_DAY


def _totals_by(history: pd.DataFrame, key: str, size: int) -> pd.DataFrame:
    """Count, recent count, mean rating, first and last time per id; NaN for ids the history never saw."""
    recent_start = history["timestamp"].max() - RECENT_WINDOW_DAYS * MS_PER_DAY
    frame = history.assign(recent=(history["timestamp"] >= recent_start).astype(float))
    grouped = frame.groupby(key)
    totals = pd.DataFrame({
        "count": grouped.size(),
        "recent_count": grouped["recent"].sum(),
        "mean_rating": grouped["rating"].mean(),
        "first": grouped["timestamp"].min(),
        "last": grouped["timestamp"].max(),
    })
    return totals.reindex(range(size))


def item_statistics(history: pd.DataFrame, n_items: int) -> pd.DataFrame:
    """One row per item with its popularity, rating and recency, measured on ``history``."""
    reference = history["timestamp"].max()
    totals = _totals_by(history, "item", n_items)
    return pd.DataFrame({
        "item_log_count": np.log1p(totals["count"]),
        "item_log_recent_count": np.log1p(totals["recent_count"]),
        "item_mean_rating": totals["mean_rating"],
        "item_age_days": _days_before(reference, totals["first"]),
        "item_days_since_last": _days_before(reference, totals["last"]),
    })


def user_statistics(history: pd.DataFrame, n_users: int, n_items: int) -> pd.DataFrame:
    """One row per user with their activity level, ratings and taste for popular items."""
    reference = history["timestamp"].max()
    totals = _totals_by(history, "user", n_users)
    item_counts = np.bincount(history["item"], minlength=n_items)
    log_popularity = np.log1p(item_counts[history["item"].to_numpy()])
    mean_log_popularity = pd.Series(log_popularity).groupby(history["user"].to_numpy()).mean()
    return pd.DataFrame({
        "user_log_count": np.log1p(totals["count"]),
        "user_mean_rating": totals["mean_rating"],
        "user_days_since_last": _days_before(reference, totals["last"]),
        "user_mean_log_item_count": mean_log_popularity.reindex(range(n_users)),
    })


def user_attributes(customers: pd.DataFrame) -> pd.DataFrame:
    """Customer attributes in the row order of the customer table (which is the dense user id)."""
    return pd.DataFrame({
        "user_home_age_years": customers["home_age_years"].to_numpy(float),
        "user_floor_area_sqft": customers["floor_area_sqft"].to_numpy(float),
        "user_annual_therms": customers["annual_therms"].to_numpy(float),
        "user_income_tier": pd.Index(INCOME_TIERS).get_indexer(customers["income_tier"]).astype(float),
        "user_is_commercial": (customers["segment"] == COMMERCIAL).to_numpy(float),
        "user_heating_system": pd.Categorical(customers["heating_system"], categories=HEATING_SYSTEMS),
    })


def item_attributes(offers: pd.DataFrame) -> pd.DataFrame:
    """Offer attributes in the row order of the offer table (which is the dense item id)."""
    net_cost = (offers["upfront_cost_usd"] - offers["rebate_usd"]).clip(lower=0).to_numpy(float)
    return pd.DataFrame({
        "item_annual_therm_savings": offers["annual_therm_savings"].to_numpy(float),
        "item_net_cost_usd": net_cost,
        "item_rebate_share": (offers["rebate_usd"] / offers["upfront_cost_usd"]).to_numpy(float),
        "item_category": pd.Categorical(offers["category"], categories=CATEGORY_NAMES),
    })


def _pair_heating_fit(categories: pd.Series, heating_systems: pd.Series) -> np.ndarray:
    """``heating_fit`` of each (categories[i], heating_systems[i]) pair, read from a small table.

    There are a few dozen distinct combinations and hundreds of thousands of pairs, so calling
    ``heating_fit`` once per pair would repeat the same work.
    """
    category_codes, category_values = pd.factorize(categories, use_na_sentinel=False)
    heating_codes, heating_values = pd.factorize(heating_systems, use_na_sentinel=False)
    table = np.array(
        [[heating_fit(category, heating) for heating in heating_values] for category in category_values], dtype=float,
    ).reshape(len(category_values), len(heating_values))  # keeps two axes when there are no pairs
    return table[category_codes, heating_codes]


def pair_features(
    users: np.ndarray, items: np.ndarray, customers: pd.DataFrame, offers: pd.DataFrame
) -> pd.DataFrame:
    """How well each offer suits each customer, from their attributes alone."""
    savings = offers["annual_therm_savings"].to_numpy(float)[items]
    net_cost = (offers["upfront_cost_usd"] - offers["rebate_usd"]).clip(lower=0).to_numpy(float)[items]
    budget = customers["income_tier"].map(INCOME_BUDGET_USD).to_numpy(float)[users]
    return pd.DataFrame({
        "pair_heating_fit": _pair_heating_fit(offers["category"].iloc[items], customers["heating_system"].iloc[users]),
        "pair_savings_share": savings / customers["annual_therms"].to_numpy(float)[users],
        "pair_payback_years": net_cost / (savings * PRICE_PER_THERM_USD),
        "pair_net_cost_to_budget": net_cost / budget,
    })


# Customer attributes whose engagement with each offer category the history can measure.
GROUP_ATTRIBUTES = ("heating_system", "income_tier", "age_band")
RATE_PRIOR_EVENTS = 20.0  # how many events of overall-rate evidence a small cell starts with


def group_engagement_rates(
    history: pd.DataFrame, customers: pd.DataFrame, offers: pd.DataFrame, users: np.ndarray, items: np.ndarray
) -> pd.DataFrame:
    """For each pair, how often customers like this one engaged with offers of this category, in the history.

    A cell is (customer attribute value, offer category). Its rate is the share of its events that were
    a click or an enrolment, shrunk toward the overall rate so that a cell with a few events says little.
    These are the attribute matches a tree would need many labels to find for itself.
    """
    customers = customers.assign(age_band=pd.cut(customers["home_age_years"], [0, 30, 60, 90, 1000], labels=False))
    category = offers["category"].to_numpy()
    cells = pd.DataFrame({
        "category": category[history["item"].to_numpy()],
        "engaged": (history["rating"] >= ENGAGED_RATING).to_numpy(float),
        **{attribute: customers[attribute].to_numpy()[history["user"].to_numpy()] for attribute in GROUP_ATTRIBUTES},
    })
    overall = cells["engaged"].mean()
    rates = {}
    for attribute in GROUP_ATTRIBUTES:
        totals = cells.groupby([attribute, "category"])["engaged"].agg(["sum", "count"])
        smoothed = (totals["sum"] + RATE_PRIOR_EVENTS * overall) / (totals["count"] + RATE_PRIOR_EVENTS)
        pair_keys = pd.MultiIndex.from_arrays([customers[attribute].to_numpy()[users], category[items]])
        rates[f"pair_{attribute}_category_rate"] = smoothed.reindex(pair_keys).fillna(overall).to_numpy()
    return pd.DataFrame(rates)


def build_features(
    frame: CandidateFrame,
    retriever_names: tuple[str, ...],
    user_stats: pd.DataFrame,
    item_stats: pd.DataFrame,
    customers: pd.DataFrame,
    offers: pd.DataFrame,
    history: pd.DataFrame,
) -> pd.DataFrame:
    """Retriever columns, then user, item and pair columns, one row per candidate."""
    ranks = pd.DataFrame(frame.ranks, columns=[f"rank_{name}" for name in retriever_names])
    scores = pd.DataFrame(frame.scores, columns=[f"score_{name}" for name in retriever_names])
    users = user_stats.join(user_attributes(customers)).iloc[frame.users].reset_index(drop=True)
    items = item_stats.join(item_attributes(offers)).iloc[frame.items].reset_index(drop=True)
    pairs = pair_features(frame.users, frame.items, customers, offers)
    pairs = pd.concat([pairs, group_engagement_rates(history, customers, offers, frame.users, frame.items)], axis=1)
    pairs["pair_popularity_gap"] = items["item_log_count"] - users["user_mean_log_item_count"]
    pairs["pair_rating_gap"] = items["item_mean_rating"] - users["user_mean_rating"]
    return pd.concat([ranks, scores, users, items, pairs], axis=1)
