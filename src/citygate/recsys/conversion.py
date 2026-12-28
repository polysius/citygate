"""Which offers turn a click into an enrolment more often than others.

lift.py measures, against the holdout, how many enrolments a click brings on average over every offer the
log happens to have shown. The offers the recommender picks are not average: they suit the customer
better, so they are clicked more often, and a click on them leads to an enrolment more often too. Using
the average for them puts the uptake too low.

This estimates how much each pair's conversion differs from that average, in two logistic regressions
fitted on the offers already shown to residential customers:

1. how likely a view of this offer by this customer is to be clicked, from their attributes and the offer;
2. how likely a clicked pair is to enrol, as a curve in the log-odds of step 1.

Only the ratio of a pair's conversion to the average over clicked offers is used. The level still comes
from the holdout, so the curve changes which offers get the measured enrolments and not how many clicked
offers bring on average. It assumes that the few enrolments on clicked offers that would have happened
anyway do not bend the curve.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from citygate.recsys.domain import (
    CATEGORY_NAMES,
    EVENT_RATING,
    HEATING_SYSTEMS,
    INCOME_TIERS,
    RESIDENTIAL,
    in_holdout,
)
from citygate.recsys.features import pair_features

# Penalty on the click model's coefficients, which number a few hundred, most of them one per offer.
CLICK_MODEL_PENALTY = 3.0
CONVERSION_MODEL_PENALTY = 1e-6  # two coefficients need next to none
# With fewer enrolled clicked pairs than this there is no curve to fit, and every pair counts as average.
MIN_ENROLLED_PAIRS = 10


def relative_conversion(
    customers: pd.DataFrame, offers: pd.DataFrame, log: pd.DataFrame, users: np.ndarray, items: np.ndarray
) -> np.ndarray:
    """For each (user, item) pair, its chance of enrolling after a click over the average click's chance.

    ``log`` has one row per event with columns ``user``, ``item`` and ``rating`` (see table.py), where the
    ids are row positions in ``customers`` and ``offers``. Commercial pairs get 1, because lift is measured
    on residential customers only.
    """
    residential = (customers["segment"] == RESIDENTIAL).to_numpy()
    offered = residential & ~in_holdout(customers["customer_id"])
    counts = _events_per_pair(log[offered[log["user"].to_numpy()]])
    clicked = counts[counts["click"] > 0]
    enrolled = (clicked["enroll"] > 0).to_numpy()
    ratio = np.ones(len(users))
    if enrolled.sum() < MIN_ENROLLED_PAIRS or enrolled.all():
        return ratio

    click_model = _fit_click_model(customers, offers, counts)

    def click_log_odds(pair_users: np.ndarray, pair_items: np.ndarray) -> np.ndarray:
        return click_model.decision_function(_design(customers, offers, pair_users, pair_items))[:, None]

    clicked_log_odds = click_log_odds(clicked["user"].to_numpy(), clicked["item"].to_numpy())
    curve = LogisticRegression(alpha=CONVERSION_MODEL_PENALTY, max_iter=1_000).fit(clicked_log_odds, enrolled)
    # The average is over clicks, not pairs, because lift.py's figure is enrolments per click.
    average = np.average(curve.predict_proba(clicked_log_odds)[:, 1], weights=clicked["click"])

    known = residential[users]
    if known.any():
        ratio[known] = curve.predict_proba(click_log_odds(users[known], items[known]))[:, 1] / average
    return ratio


def _events_per_pair(log: pd.DataFrame) -> pd.DataFrame:
    """One row per (user, item) with how often it was viewed, clicked and enrolled in."""
    kinds = log["rating"].map({rating: event for event, rating in EVENT_RATING.items()})
    counts = log.groupby(["user", "item", kinds.rename("event")]).size().unstack(fill_value=0)
    return counts.reindex(columns=list(EVENT_RATING), fill_value=0).reset_index()


def _fit_click_model(customers: pd.DataFrame, offers: pd.DataFrame, counts: pd.DataFrame) -> LogisticRegression:
    """The chance that a view is clicked. Each pair is a row of clicked views and a row of the others."""
    design = _design(customers, offers, counts["user"].to_numpy(), counts["item"].to_numpy())
    clicks = np.minimum(counts["click"], counts["view"]).to_numpy()
    others = counts["view"].to_numpy() - clicks
    rows = sparse.vstack([design[clicks > 0], design[others > 0]]).tocsr()
    clicked = np.repeat([1, 0], [(clicks > 0).sum(), (others > 0).sum()])
    weights = np.concatenate([clicks[clicks > 0], others[others > 0]])
    model = LogisticRegression(alpha=CLICK_MODEL_PENALTY, max_iter=500)
    return model.fit(rows, clicked, sample_weight=weights)


def _design(customers: pd.DataFrame, offers: pd.DataFrame, users: np.ndarray, items: np.ndarray) -> sparse.csr_matrix:
    """Columns for the click model: how the offer suits the customer, their taste for its category, the offer."""
    pairs = pair_features(users, items, customers, offers)
    suits = np.column_stack([
        pairs["pair_heating_fit"],
        np.log(pairs["pair_heating_fit"]),
        np.log1p(pairs["pair_net_cost_to_budget"]),
        np.log1p(pairs["pair_payback_years"]),
    ])
    category = _one_hot(offers["category"], CATEGORY_NAMES)
    who = _customer_columns(customers)
    taste = (who[users][:, :, None] * category[items][:, None, :]).reshape(len(users), -1)
    offer = sparse.csr_matrix((np.ones(len(items)), (np.arange(len(items)), items)), shape=(len(items), len(offers)))
    return sparse.hstack([sparse.csr_matrix(suits), sparse.csr_matrix(taste), offer]).tocsr()


def _customer_columns(customers: pd.DataFrame) -> np.ndarray:
    """One row per customer: heating system, income tier, standardised age, size and usage, and a constant."""
    numeric = np.column_stack([
        customers["home_age_years"].to_numpy(float),
        np.log(customers["floor_area_sqft"].to_numpy(float)),
        np.log(customers["annual_therms"].to_numpy(float)),
    ])
    spread = numeric.std(axis=0)
    return np.column_stack([
        _one_hot(customers["heating_system"], HEATING_SYSTEMS),
        _one_hot(customers["income_tier"], INCOME_TIERS),
        (numeric - numeric.mean(axis=0)) / np.where(spread > 0, spread, 1.0),
        np.ones(len(customers)),
    ])


def _one_hot(values: pd.Series, levels: tuple[str, ...]) -> np.ndarray:
    return (values.to_numpy()[:, None] == np.array(levels)).astype(float)
