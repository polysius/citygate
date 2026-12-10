"""Builds every retriever and baseline from one configuration so scripts compare the same models.

Ported from two-stage-recsys src/registry.rs, without its two-tower entry (see the package docstring).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from citygate.recsys.als import AlsConfig, fit_als
from citygate.recsys.baselines import ItemItemCf, Popularity
from citygate.recsys.retrieval import Retriever

# Every model that can propose candidates, in the order the reports list them.
RETRIEVER_NAMES = ("popularity", "recent_popularity", "item_item_cf", "als")


@dataclass(frozen=True)
class RetrieverConfig:
    recent_window_days: int = 90
    item_cf_neighbors: int = 50
    als: AlsConfig = field(default_factory=AlsConfig)


@dataclass(frozen=True)
class RetrieverSet:
    """Fitted models' score matrices in a fixed order, as the ranking stage consumes them."""

    names: tuple[str, ...]
    score_matrices: tuple[np.ndarray, ...]

    @classmethod
    def from_models(cls, models: dict[str, Retriever]) -> RetrieverSet:
        return cls(tuple(models), tuple(model.score_matrix() for model in models.values()))

    def scores(self, name: str) -> np.ndarray:
        return self.score_matrices[self.names.index(name)]


def fit_retrievers(
    n_users: int, n_items: int, train: pd.DataFrame, config: RetrieverConfig, seed: int
) -> RetrieverSet:
    """Fit every retriever on ``train``, a log of engagements."""
    return RetrieverSet.from_models({
        "popularity": Popularity(n_users, n_items, train),
        "recent_popularity": Popularity(n_users, n_items, train, window_days=config.recent_window_days),
        "item_item_cf": ItemItemCf(n_users, n_items, config.item_cf_neighbors, train),
        "als": fit_als(n_users, n_items, train, config.als, seed),
    })
