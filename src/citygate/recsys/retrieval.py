"""Top-k selection that skips blocked items, and exact retrieval over item embeddings.

Ported from two-stage-recsys src/recommender.rs and src/retrieval/embeddings.rs. Every retriever here
hands back a dense (users, items) score matrix. A catalogue of a few hundred offers makes a full scan
exact and cheap, so differences between retrievers come from the model and not from approximate search.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

NO_ITEM = -1


class Retriever(Protocol):
    def score_matrix(self) -> np.ndarray:
        """Scores of shape (users, items); higher is better."""
        ...


def tie_break_key(items: np.ndarray) -> np.ndarray:
    """A fixed shuffle of item ids, used to order items whose scores are equal.

    Raw item ids follow the order of the offer table, which can track launch date and so popularity
    in the evaluation window. Breaking ties by id would hand tied items that information. Multiplying
    by an odd constant is a bijection on uint32, so distinct ids never collide.
    """
    return np.asarray(items, dtype=np.uint32) * np.uint32(0x9E3779B1)


def top_k_unseen(scores: np.ndarray, blocked: np.ndarray, k: int) -> np.ndarray:
    """The ``k`` best item ids per row, best first, never an item blocked for that row.

    Equal scores are ordered by ``tie_break_key``, so results are repeatable. A row with fewer than ``k``
    unblocked items (or a catalogue smaller than ``k``) is padded with ``NO_ITEM``.
    """
    n_items = scores.shape[1]
    tie = np.broadcast_to(tie_break_key(np.arange(n_items)), scores.shape)
    worst_first = np.where(blocked, np.inf, -scores)
    order = np.lexsort((tie, worst_first), axis=1)[:, :k]
    top = np.take_along_axis(worst_first, order, axis=1)
    chosen = np.where(np.isinf(top), NO_ITEM, order)
    return np.pad(chosen, ((0, 0), (0, k - chosen.shape[1])), constant_values=NO_ITEM)


class EmbeddingRetriever:
    """Recommends by inner product between a user vector and every item vector (ALS uses this)."""

    def __init__(self, user_vectors: np.ndarray, item_vectors: np.ndarray) -> None:
        self.user_vectors = user_vectors
        self.item_vectors = item_vectors

    def score_matrix(self) -> np.ndarray:
        return self.user_vectors @ self.item_vectors.T
