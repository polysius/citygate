"""Alternating least squares matrix factorisation for implicit feedback. Ported from src/retrieval/als.rs.

Follows Hu, Koren and Volinsky: every observed pair has confidence ``alpha``, every other pair
confidence 1, and each side is re-solved in turn while the other side is held fixed. ``alpha`` scales
the confidence of every observed interaction. Without it, ALS treats a single observed event as weak
evidence and ranks poorly.

Each row is solved with a few conjugate gradient steps started from its previous value, which is what
the ``implicit`` library does. The per-row matrix is never formed: a step costs ``factors^2`` for the
Gram term plus one pass over the row's observed items. All rows are solved together as batched vectors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse

from citygate.recsys.retrieval import EmbeddingRetriever
from citygate.recsys.table import binary_user_item

CG_STEPS = 3


@dataclass(frozen=True)
class AlsConfig:
    factors: int = 8
    regularization: float = 1.0
    iterations: int = 12
    alpha: float = 5.0


def fit_als(
    n_users: int, n_items: int, train: pd.DataFrame, config: AlsConfig, seed: int
) -> EmbeddingRetriever:
    user_items = binary_user_item(train, n_users, n_items)
    item_users = user_items.T.tocsr()
    rng = np.random.default_rng(seed)
    user_factors = rng.random((n_users, config.factors)) * 0.01
    item_factors = rng.random((n_items, config.factors)) * 0.01
    for _ in range(config.iterations):
        user_factors = solve_side(user_factors, item_factors, user_items, config)
        item_factors = solve_side(item_factors, user_factors, item_users, config)
    return EmbeddingRetriever(user_factors, item_factors)


def regularised_gram(factors: np.ndarray, regularization: float) -> np.ndarray:
    """``Y'Y + regularization * I``."""
    return factors.T @ factors + regularization * np.eye(factors.shape[1])


def apply_matrix(
    gram: np.ndarray, extra_weight: float, observed: sparse.csr_matrix, other: np.ndarray, vectors: np.ndarray
) -> np.ndarray:
    """Row by row, ``(gram + extra_weight * sum_{i in observed} y_i y_i') x``, without building the sum."""
    rows = np.repeat(np.arange(observed.shape[0]), np.diff(observed.indptr))
    similarity = np.einsum("nf,nf->n", vectors[rows], other[observed.indices])
    weighted = sparse.csr_matrix((similarity, observed.indices, observed.indptr), shape=observed.shape)
    return vectors @ gram + extra_weight * (weighted @ other)


def solve_side(
    target: np.ndarray, other: np.ndarray, observed: sparse.csr_matrix, config: AlsConfig
) -> np.ndarray:
    """Recomputes every row of ``target`` from the fixed ``other`` factors.

    For one row with observed columns S, the solution of the weighted ridge problem is
    ``(Y'Y + reg*I + (alpha - 1) * sum_{i in S} y_i y_i') x = alpha * sum_{i in S} y_i``.
    """
    gram = regularised_gram(other, config.regularization)
    extra_weight = config.alpha - 1.0
    x = target.copy()
    right_hand_side = config.alpha * (observed @ other)
    residual = right_hand_side - apply_matrix(gram, extra_weight, observed, other, x)
    direction = residual.copy()
    residual_norm = np.einsum("nf,nf->n", residual, residual)

    for _ in range(CG_STEPS):
        product = apply_matrix(gram, extra_weight, observed, other, direction)
        curvature = np.einsum("nf,nf->n", direction, product)
        live = (curvature > 0) & (residual_norm > 0)
        step = np.divide(residual_norm, curvature, out=np.zeros_like(curvature), where=live)[:, None]
        x += step * direction
        residual -= step * product
        new_norm = np.einsum("nf,nf->n", residual, residual)
        blend = np.divide(new_norm, residual_norm, out=np.zeros_like(new_norm), where=live)[:, None]
        direction = residual + blend * direction
        residual_norm = new_norm

    x[np.diff(observed.indptr) == 0] = 0.0  # a row with nothing observed has no taste to learn
    return x
