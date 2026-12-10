"""Interaction log, dense ids and the time-based split. Ported from two-stage-recsys src/table.rs.

Every interaction before the validation cutoff goes to train, every interaction before the test
cutoff goes to validation, and the rest goes to test. No future interaction can leak into an earlier
split, which ``assert_no_time_leakage`` checks.

A log is a DataFrame with columns ``user``, ``item`` (dense ids), ``rating`` (what the event is worth)
and ``timestamp`` (milliseconds since the epoch), sorted by time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from citygate.recsys.domain import EVENT_RATING

MS_PER_DAY = 24 * 60 * 60 * 1000.0
LOG_COLUMNS = ("user", "item", "rating", "timestamp")


@dataclass(frozen=True)
class Interactions:
    table: pd.DataFrame
    n_users: int
    n_items: int


def factorize_events(
    events: pd.DataFrame, customer_ids: pd.Series, offer_ids: pd.Series
) -> Interactions:
    """Dense ids in the order of the customer and offer tables, and the event log sorted by time.

    The source assigns ids by first appearance in the log. Here ids follow the dimension tables, so a
    customer or offer with no events still has an id (and counts in catalogue coverage).
    """
    users = pd.Index(customer_ids).get_indexer(events["customer_id"])
    items = pd.Index(offer_ids).get_indexer(events["offer_id"])
    if (users < 0).any() or (items < 0).any():
        raise ValueError("interactions refer to a customer or offer that is not in the dimension tables")
    unknown_events = set(events["event"]) - set(EVENT_RATING)
    if unknown_events:
        raise ValueError(f"unknown event kinds {sorted(unknown_events)}")
    timestamp = pd.to_datetime(events["ts"]).astype("datetime64[ms]").astype("int64")
    table = pd.DataFrame({
        "user": users.astype(np.int64),
        "item": items.astype(np.int64),
        "rating": events["event"].map(EVENT_RATING).to_numpy(dtype=float),
        "timestamp": timestamp.to_numpy(),
    })
    table = table.sort_values("timestamp", kind="stable").reset_index(drop=True)
    return Interactions(table, n_users=len(customer_ids), n_items=len(offer_ids))


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    val_start: float  # timestamps (ms) where the validation and test windows begin
    test_start: float
    # Evaluation rows removed because the user or the item is not in train.
    dropped_unseen_share: float
    unknown_user_share: float
    unknown_item_share: float


def time_split(table: pd.DataFrame, val_fraction: float, test_fraction: float) -> Split:
    """Split by timestamp quantile.

    Evaluation rows are kept only for users and items that appear in train. A collaborative model
    cannot score an unseen id, so those rows would measure cold start, not ranking. The share
    removed is reported so the filter is visible.
    """
    timestamps = np.sort(table["timestamp"].to_numpy())
    val_start = np.quantile(timestamps, 1.0 - val_fraction - test_fraction)
    test_start = np.quantile(timestamps, 1.0 - test_fraction)

    before_val = table["timestamp"] < val_start
    train, evaluation = table[before_val], table[~before_val]

    user_known = evaluation["user"].isin(train["user"])
    item_known = evaluation["item"].isin(train["item"])
    known = user_known & item_known
    is_val = evaluation["timestamp"] < test_start
    return Split(
        train=train.reset_index(drop=True),
        val=evaluation[known & is_val].reset_index(drop=True),
        test=evaluation[known & ~is_val].reset_index(drop=True),
        val_start=float(val_start),
        test_start=float(test_start),
        dropped_unseen_share=float((~known).mean()),
        unknown_user_share=float((~user_known).mean()),
        unknown_item_share=float((~item_known).mean()),
    )


def assert_no_time_leakage(split: Split) -> None:
    """Fails if any split contains an interaction earlier than the previous split's latest."""
    for name, part in (("train", split.train), ("val", split.val), ("test", split.test)):
        if part.empty:
            raise ValueError(f"{name} split is empty, so ordering cannot be checked")
    if split.train["timestamp"].max() > split.val["timestamp"].min():
        raise ValueError("validation contains interactions older than the end of train")
    if split.val["timestamp"].max() > split.test["timestamp"].min():
        raise ValueError("test contains interactions older than the end of validation")


def engaged(table: pd.DataFrame, minimum_rating: float) -> pd.DataFrame:
    """Rows whose event is worth at least ``minimum_rating``; views are exposure, not engagement."""
    return table[table["rating"] >= minimum_rating]


def pair_matrix(table: pd.DataFrame, n_users: int, n_items: int, minimum_rating: float = 0.0) -> np.ndarray:
    """A (users, items) boolean matrix: True where the user has a row for the item worth ``minimum_rating``."""
    rows = engaged(table, minimum_rating)
    matrix = np.zeros((n_users, n_items), dtype=bool)
    matrix[rows["user"].to_numpy(), rows["item"].to_numpy()] = True
    return matrix


def binary_user_item(table: pd.DataFrame, n_users: int, n_items: int) -> sparse.csr_matrix:
    """The user-by-item matrix of distinct pairs as a sparse 0/1 matrix."""
    pairs = table[["user", "item"]].drop_duplicates()
    data = np.ones(len(pairs))
    return sparse.csr_matrix((data, (pairs["user"], pairs["item"])), shape=(n_users, n_items))
