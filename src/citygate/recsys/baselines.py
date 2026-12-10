"""Non-personalised and neighbourhood baselines. Ported from two-stage-recsys src/baselines.rs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse

from citygate.recsys.table import MS_PER_DAY, binary_user_item


class Popularity:
    """Recommends the items with the most interactions, identical for every user.

    With a window it counts only the last ``window_days`` of the log it is fit on.
    """

    def __init__(self, n_users: int, n_items: int, train: pd.DataFrame, window_days: int | None = None) -> None:
        if window_days is not None:
            cutoff = train["timestamp"].max() - window_days * MS_PER_DAY
            train = train[train["timestamp"] >= cutoff]
        self.n_users = n_users
        self.scores = np.bincount(train["item"], minlength=n_items).astype(float)

    def score_matrix(self) -> np.ndarray:
        return np.broadcast_to(self.scores, (self.n_users, len(self.scores)))


class ItemItemCf:
    """Cosine item-item collaborative filtering keeping the strongest neighbours per item."""

    def __init__(self, n_users: int, n_items: int, n_neighbors: int, train: pd.DataFrame) -> None:
        self.history = binary_user_item(train, n_users, n_items)
        co_counts = (self.history.T @ self.history).toarray()
        np.fill_diagonal(co_counts, 0.0)  # an item is not its own neighbour
        norms = np.sqrt(np.maximum(np.asarray(self.history.sum(axis=0)).ravel(), 1.0))
        similarity = co_counts / np.outer(norms, norms)
        self.neighbours = sparse.csr_matrix(_keep_strongest(similarity, n_neighbors))

    def score_matrix(self) -> np.ndarray:
        """For each item, the summed similarity to the items the user holds, among its strongest neighbours."""
        return np.asarray((self.history @ self.neighbours.T).todense())


def _keep_strongest(similarity: np.ndarray, n_neighbors: int) -> np.ndarray:
    """Zero every entry of a row except its ``n_neighbors`` largest; ties go to the lower id."""
    n_items = similarity.shape[0]
    kept = np.zeros_like(similarity)
    if n_neighbors >= n_items:
        return similarity
    strongest = np.argsort(-similarity, axis=1, kind="stable")[:, :n_neighbors]
    rows = np.arange(n_items)[:, None]
    kept[rows, strongest] = similarity[rows, strongest]
    return kept
