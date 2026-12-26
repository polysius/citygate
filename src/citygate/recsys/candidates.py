"""Merge the candidates proposed by several retrievers into one list per user.

Ported from two-stage-recsys src/ranking/candidates.rs. Because every retriever here can score any
pair (see retrieval.py), the score columns exist for all retrievers, not only embedding ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from citygate.recsys.registry import RetrieverSet
from citygate.recsys.retrieval import NO_ITEM, top_k_unseen


@dataclass(frozen=True)
class CandidateFrame:
    """Distinct candidate (user, item) pairs, grouped by user in the order of ``query_users``.

    ``ranks`` holds, for every pair, one value per retriever: 1 is best, NaN when that retriever did
    not propose the item. ``scores`` holds the retriever's score for the pair whether or not it proposed it.
    """

    users: np.ndarray
    items: np.ndarray
    ranks: np.ndarray  # (rows, retrievers)
    scores: np.ndarray  # (rows, retrievers)
    group_sizes: np.ndarray  # one per query user
    query_users: np.ndarray

    def __len__(self) -> int:
        return len(self.items)


def generate_candidates(
    retrievers: RetrieverSet,
    query_users: np.ndarray,
    blocked: np.ndarray,
    per_retriever: int,
    seed: int,
) -> CandidateFrame:
    """The top ``per_retriever`` unblocked items of each retriever, merged, for each of ``query_users``.

    A score of exactly zero means the retriever has no evidence about the pair (the customer or the offer has
    no history), so it proposes nothing for it rather than an arbitrary item. A customer with no history is
    left with what is popular.
    """
    blocked = blocked[query_users]
    n_query, n_items = blocked.shape
    rank_matrices, score_matrices = [], []
    for scores in retrievers.score_matrices:
        scores = scores[query_users]
        top = top_k_unseen(scores, blocked | (scores == 0), per_retriever)
        ranks = np.full((n_query, n_items), np.nan)
        positions = np.arange(per_retriever)[None, :] + 1.0
        proposed = top != NO_ITEM
        rows = np.broadcast_to(np.arange(n_query)[:, None], top.shape)
        ranks[rows[proposed], top[proposed]] = np.broadcast_to(positions, top.shape)[proposed]
        rank_matrices.append(ranks)
        score_matrices.append(scores)

    proposed_by_any = np.any([~np.isnan(ranks) for ranks in rank_matrices], axis=0)
    group, item = np.nonzero(proposed_by_any)
    # Order candidates randomly inside each user. Tied model scores are then broken by chance, not by
    # item id, and item ids can track launch date and so popularity in the window being predicted.
    shuffle = np.lexsort((np.random.default_rng(seed).random(len(group)), group))
    group, item = group[shuffle], item[shuffle]
    return CandidateFrame(
        users=query_users[group],
        items=item,
        ranks=np.column_stack([ranks[group, item] for ranks in rank_matrices]),
        scores=np.column_stack([scores[group, item] for scores in score_matrices]),
        group_sizes=np.bincount(group, minlength=n_query),
        query_users=query_users,
    )


def label_candidates(frame: CandidateFrame, positives: np.ndarray) -> np.ndarray:
    """1 when the pair is True in the (users, items) boolean matrix ``positives``, else 0."""
    return positives[frame.users, frame.items].astype(int)
