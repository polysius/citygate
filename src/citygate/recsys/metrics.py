"""Ranking metrics. Ported from two-stage-recsys src/metrics.rs.

``recommended`` is an (n_users, width) array of item ids, best item first. ``relevant`` holds one
collection of relevant item ids per user, in the same row order.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence

import numpy as np


def _hits(recommended: np.ndarray, relevant: Sequence[Collection[int]], k: int) -> np.ndarray:
    """A (users, k) boolean array: True where the item at that rank is relevant."""
    return np.array([[item in truth for item in row[:k]] for row, truth in zip(recommended, relevant, strict=True)])


def recall_at_k(recommended: np.ndarray, relevant: Sequence[Collection[int]], k: int) -> float:
    found = _hits(recommended, relevant, k).sum(axis=1)
    return float(np.mean(found / np.array([len(truth) for truth in relevant])))


def _discount(rank_from_zero: np.ndarray) -> np.ndarray:
    return 1.0 / np.log2(rank_from_zero + 2.0)


def ndcg_per_user(recommended: np.ndarray, relevant: Sequence[Collection[int]], k: int) -> np.ndarray:
    gained = (_hits(recommended, relevant, k) * _discount(np.arange(k))).sum(axis=1)
    ideal = np.array([_discount(np.arange(min(len(truth), k))).sum() for truth in relevant])
    return gained / ideal


def ndcg_at_k(recommended: np.ndarray, relevant: Sequence[Collection[int]], k: int) -> float:
    return float(ndcg_per_user(recommended, relevant, k).mean())


def hit_per_user(recommended: np.ndarray, relevant: Sequence[Collection[int]], k: int) -> np.ndarray:
    """True when any of the top-k items is relevant to the user."""
    return _hits(recommended, relevant, k).any(axis=1)


def mrr(recommended: np.ndarray, relevant: Sequence[Collection[int]]) -> float:
    """Mean reciprocal rank of the first relevant item (0 when none is recommended)."""
    hits = _hits(recommended, relevant, recommended.shape[1])
    first = hits.argmax(axis=1)
    return float(np.mean(np.where(hits.any(axis=1), 1.0 / (first + 1.0), 0.0)))


def catalogue_coverage(recommended: np.ndarray, n_items: int, k: int) -> float:
    """Share of the catalogue that appears in at least one user's top-k."""
    shown = np.unique(recommended[:, :k])
    return float(np.count_nonzero(shown >= 0) / n_items)


def popularity_bias(recommended: np.ndarray, item_popularity: np.ndarray, k: int) -> float:
    """Average train popularity of recommended items, divided by the catalogue average.

    1.0 means recommendations are as popular as a random item; larger means more popular.
    """
    shown = recommended[:, :k]
    return float(item_popularity[shown[shown >= 0]].mean() / item_popularity.mean())


def evaluate(
    recommended: np.ndarray,
    relevant: Sequence[Collection[int]],
    item_popularity: np.ndarray,
    k_values: Sequence[int],
) -> dict[str, float]:
    """Metric name to value. Names look like ``recall@10`` or ``mrr``."""
    n_items = len(item_popularity)
    results = {"mrr": mrr(recommended, relevant)}
    for k in k_values:
        results[f"recall@{k}"] = recall_at_k(recommended, relevant, k)
        results[f"ndcg@{k}"] = ndcg_at_k(recommended, relevant, k)
        results[f"coverage@{k}"] = catalogue_coverage(recommended, n_items, k)
        results[f"pop_bias@{k}"] = popularity_bias(recommended, item_popularity, k)
    return results
