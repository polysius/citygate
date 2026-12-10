"""Second stage: candidates and features for the users who could be recommended something.

Ported from two-stage-recsys src/ranking/mod.rs. The source builds a stage only for users with a
positive in the evaluation window. This builds it for every user with history, because calibrating
enrolment odds needs the users who did not enrol as much as those who did.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from citygate.recsys.candidates import CandidateFrame, generate_candidates, label_candidates
from citygate.recsys.domain import ENGAGED_RATING, ENROLLED_RATING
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
    enrolled: np.ndarray  # label per candidate: enrolled in the window
    blocked: np.ndarray  # (users, items) pairs that cannot be recommended
    window_days: float
    candidate_recall: float  # share of engaged pairs in the window that the candidates contain


def blocked_pairs(history: pd.DataFrame, catalogue: Catalogue) -> np.ndarray:
    """Pairs a recommendation must skip: already acted on, or offered to the wrong segment."""
    acted_on = pair_matrix(history, catalogue.n_users, catalogue.n_items, ENGAGED_RATING)
    return acted_on | catalogue.ineligible


def build_stage(
    retrievers: RetrieverSet,
    history: pd.DataFrame,
    window: pd.DataFrame | None,
    window_days: float,
    catalogue: Catalogue,
    per_retriever: int,
    seed: int,
) -> Stage:
    """Candidates and features for every user in ``history``, labelled by what happens in ``window``.

    With no window (serving time) the labels are all zero.
    """
    n_users, n_items = catalogue.n_users, catalogue.n_items
    blocked = blocked_pairs(history, catalogue)
    query_users = np.unique(history["user"].to_numpy())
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
        engaged = enrolled = np.zeros(len(frame), dtype=int)
        recall = float("nan")
    else:
        engaged_in_window = pair_matrix(window, n_users, n_items, ENGAGED_RATING) & ~blocked
        enrolled_in_window = pair_matrix(window, n_users, n_items, ENROLLED_RATING) & ~blocked
        engaged = label_candidates(frame, engaged_in_window)
        enrolled = label_candidates(frame, enrolled_in_window)
        recall = engaged.sum() / max(engaged_in_window[query_users].sum(), 1)
    return Stage(frame, features, engaged, enrolled, blocked, window_days, float(recall))
