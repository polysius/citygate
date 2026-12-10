"""Exact inner-product search over L2-normalised embeddings, in plain numpy.

The source project used a FAISS flat index. A flat index is an exact search, so this
gives the same neighbours; at a few hundred gallery photos the dependency is not worth it.
"""

import numpy as np


def l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.clip(norms, 1e-12, None)


class GalleryIndex:
    """Flat index: with unit vectors, inner product equals cosine similarity."""

    def __init__(self, gallery_embeddings: np.ndarray):
        self._vectors = l2_normalize(np.asarray(gallery_embeddings, dtype=np.float64))

    @property
    def size(self) -> int:
        return len(self._vectors)

    def search(self, query_embeddings: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores, gallery_ids), each of shape (num_queries, k), best first."""
        k = min(k, self.size)
        queries = l2_normalize(np.asarray(query_embeddings, dtype=np.float64))
        similarity = queries @ self._vectors.T
        # argpartition finds the k best in linear time; only those k are then sorted.
        # A stable sort keeps equal scores in gallery order, so results repeat exactly.
        candidates = np.argpartition(-similarity, k - 1, axis=1)[:, :k] if k < self.size else (
            np.broadcast_to(np.arange(self.size), similarity.shape)
        )
        candidate_scores = np.take_along_axis(similarity, candidates, axis=1)
        order = np.argsort(-candidate_scores, axis=1, kind="stable")
        ids = np.take_along_axis(candidates, order, axis=1)
        return np.take_along_axis(similarity, ids, axis=1), ids
