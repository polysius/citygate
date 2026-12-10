"""Classify photos by a similarity-weighted vote of their nearest labelled library photos.

Pure functions over embeddings and labels: no warehouse, no files.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from citygate.core.contracts import DEFECT_CLASSES
from citygate.vision.index import GalleryIndex
from citygate.vision.metrics import average_precision, recall_at_k

VOTE_NEIGHBOURS = 5


@dataclass(frozen=True)
class Vote:
    label: str
    confidence: float  # the winner's share of the similarity-weighted vote, in (0, 1]


def vote(scores: np.ndarray, labels: Sequence[str]) -> Vote:
    """Each neighbour votes for its label with weight equal to its similarity.

    A tie goes to the class listed first in ``DEFECT_CLASSES``, so results repeat exactly.
    """
    weights = np.clip(scores, 0.0, None)
    if weights.sum() == 0:
        weights = np.ones_like(weights)
    totals = {label: 0.0 for label in DEFECT_CLASSES}
    for label, weight in zip(labels, weights, strict=True):
        totals[label] += float(weight)
    winner = max(DEFECT_CLASSES, key=lambda label: totals[label])
    return Vote(winner, totals[winner] / float(weights.sum()))


def classify(
    queries: np.ndarray, library: np.ndarray, library_labels: Sequence[str], k: int = VOTE_NEIGHBOURS
) -> list[Vote]:
    """One vote per query embedding, over the ``k`` library photos nearest to it."""
    scores, ids = GalleryIndex(library).search(queries, k)
    labels = np.asarray(library_labels)
    return [vote(row_scores, labels[row_ids]) for row_scores, row_ids in zip(scores, ids, strict=True)]


def leave_one_out(embeddings: np.ndarray, labels: Sequence[str]) -> tuple[float, float]:
    """Recall@1 and mean average precision when each library photo is searched among the others.

    The photo itself is removed from its own ranking; without that every query would
    match itself and recall@1 would be 1.0 whatever the embedder.
    """
    labels = np.asarray(labels)
    count = len(labels)
    _, ids = GalleryIndex(embeddings).search(embeddings, count)
    others = ids != np.arange(count)[:, None]
    ranked_ids = ids[others].reshape(count, count - 1)
    relevance = labels[ranked_ids] == labels[:, None]
    answerable = relevance.any(axis=1)  # a class with a single photo has nothing to find
    return (
        float(recall_at_k(relevance[answerable], 1).mean()),
        float(average_precision(relevance[answerable]).mean()),
    )
