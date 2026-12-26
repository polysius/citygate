"""Second stage: candidates and features for the users who could be recommended something.

Ported from two-stage-recsys src/ranking/mod.rs. The source builds a stage only for users with a
positive in the evaluation window. This builds it for every user with history, because calibrating
click odds needs the users who did not click as much as those who did, and at serving time for every
customer, with history or without.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from citygate.recsys.candidates import CandidateFrame, generate_candidates, label_candidates
from citygate.recsys.domain import ENGAGED_RATING, EVENT_RATING
from citygate.recsys.features import build_features, item_statistics, user_statistics
from citygate.recsys.registry import RetrieverSet
from citygate.recsys.table import pair_matrix


@dataclass(frozen=True)
class Catalogue:
    """The dimension tables the ranking stage reads, and which (customer, offer) pairs can never be offered."""

    customers: pd.DataFrame
    offers: pd.DataFrame
    ineligible: np.ndarray  # (users, items) True where the offer is for the other segment

    @property
    def n_users(self) -> int:
        return len(self.customers)

    @property
    def n_items(self) -> int:
        return len(self.offers)


@dataclass(frozen=True)
class Stage:
    frame: CandidateFrame
    features: pd.DataFrame
    engaged: np.ndarray  # label per candidate: clicked or enrolled in the window
    shown: np.ndarray  # True per candidate the customer viewed in the window
    blocked: np.ndarray  # (users, items) pairs that cannot be recommended
    candidate_recall: float  # share of engaged pairs in the window that the candidates contain


def blocked_pairs(history: pd.DataFrame, catalogue: Catalogue) -> np.ndarray:
    """Pairs a recommendation must skip: already acted on, or offered to the wrong segment."""
    acted_on = pair_matrix(history, catalogue.n_users, catalogue.n_items, ENGAGED_RATING)
    return acted_on | catalogue.ineligible


def build_stage(
    retrievers: RetrieverSet,
    history: pd.DataFrame,
    window: pd.DataFrame | None,
    catalogue: Catalogue,
    per_retriever: int,
    seed: int,
) -> Stage:
    """Candidates and features for users, labelled by what happens in ``window``.

    The users are those in ``history``. With no window it is serving time: every customer gets candidates
    and the labels are all zero.
    """
    n_users, n_items = catalogue.n_users, catalogue.n_items
    blocked = blocked_pairs(history, catalogue)
    query_users = np.arange(n_users) if window is None else np.unique(history["user"].to_numpy())
    frame = generate_candidates(retrievers, query_users, blocked, per_retriever, seed)
    features = build_features(
        frame,
        retrievers.names,
        user_statistics(history, n_users, n_items),
        item_statistics(history, n_items),
        catalogue.customers,
        catalogue.offers,
        history,
    )
    if window is None:
        engaged = np.zeros(len(frame), dtype=int)
        shown = np.zeros(len(frame), dtype=bool)
        recall = float("nan")
    else:
        engaged_in_window = pair_matrix(window, n_users, n_items, ENGAGED_RATING) & ~blocked
        viewed_in_window = pair_matrix(window[window["rating"] == EVENT_RATING["view"]], n_users, n_items)
        engaged = label_candidates(frame, engaged_in_window)
        shown = label_candidates(frame, viewed_in_window).astype(bool)
        recall = engaged.sum() / max(engaged_in_window[query_users].sum(), 1)
    return Stage(frame, features, engaged, shown, blocked, float(recall))
