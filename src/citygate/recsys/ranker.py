"""The second-stage ranker: LightGBM lambdarank over retrieved candidates, with calibrated enrolment odds.

The source repo ranks with a hand-written LambdaMART (src/lambdamart.rs, src/ranking/ranker.rs). This
port uses LightGBM's lambdarank instead. The source measured the two at parity: its LambdaMART scored
validation NDCG@10 0.852 against 0.855 for LightGBM with the same settings (RESULTS.md, on its synthetic
test), so nothing is lost by using the library and 1,400 lines of tree code are not carried over.

A ranker score orders items for one customer; it is not a probability. ``fit_calibrator`` maps scores to
the chance the pair ends in an enrolment, using enrolment outcomes of customers the ranker never trained on.
"""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from citygate.recsys.retrieval import top_k_unseen

MIN_CALIBRATION_ENROLMENTS = 5
DAYS_PER_PLAN_YEAR = 365.0


@dataclass(frozen=True)
class RankerConfig:
    n_estimators: int = 400
    learning_rate: float = 0.03
    num_leaves: int = 7
    min_child_samples: int = 100
    subsample: float = 0.8
    subsample_freq: int = 1
    colsample_bytree: float = 0.8
    holdout_fraction: float = 0.3  # share of users held out to stop boosting early and to calibrate
    early_stopping_rounds: int = 60
    eval_at: int = 10


@dataclass(frozen=True)
class TrainedRanker:
    model: lgb.LGBMRanker
    calibrator: LogisticRegression
    window_days: float  # how long the window the calibrator saw outcomes in lasted

    def score(self, features: pd.DataFrame) -> np.ndarray:
        return self.model.predict(features)

    def enroll_probability(self, scores: np.ndarray, horizon_days: float = DAYS_PER_PLAN_YEAR) -> np.ndarray:
        """Chance of enrolling within ``horizon_days``.

        The calibrator learned the chance within the label window. The horizon is longer, and a constant
        enrolment hazard turns one into the other: ``1 - (1 - p_window) ** (horizon / window)``.
        """
        in_window = self.calibrator.predict_proba(scores[:, None])[:, 1]
        return 1.0 - (1.0 - in_window) ** (horizon_days / self.window_days)


def holdout_groups(n_groups: int, fraction: float, seed: int) -> np.ndarray:
    """A boolean mask over groups (users).

    The split is by user, never by row: lambdarank compares items inside one list.
    """
    held_out = np.zeros(n_groups, dtype=bool)
    held_out[np.random.default_rng(seed).permutation(n_groups)[: int(n_groups * fraction)]] = True
    return held_out


def _rows_of_groups(group_sizes: np.ndarray, keep: np.ndarray) -> np.ndarray:
    return np.repeat(keep, group_sizes)


def train_ranker(
    features: pd.DataFrame,
    labels: np.ndarray,
    group_sizes: np.ndarray,
    held_out: np.ndarray,
    config: RankerConfig,
    seed: int,
) -> lgb.LGBMRanker:
    """Fit on the users that are not held out, and stop early on the held-out ones.

    Only users with at least one positive take part: a list with no positive gives lambdarank nothing to learn.
    """
    group_of_row = np.repeat(np.arange(len(group_sizes)), group_sizes)
    has_positive = np.bincount(group_of_row, weights=labels, minlength=len(group_sizes)) > 0
    fit_groups, stop_groups = ~held_out & has_positive, held_out & has_positive
    fit_rows, stop_rows = _rows_of_groups(group_sizes, fit_groups), _rows_of_groups(group_sizes, stop_groups)

    model = lgb.LGBMRanker(
        objective="lambdarank",
        n_estimators=config.n_estimators,
        learning_rate=config.learning_rate,
        num_leaves=config.num_leaves,
        min_child_samples=config.min_child_samples,
        subsample=config.subsample,
        subsample_freq=config.subsample_freq,
        colsample_bytree=config.colsample_bytree,
        lambdarank_truncation_level=30,
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )
    model.fit(
        features[fit_rows],
        labels[fit_rows],
        group=group_sizes[fit_groups],
        eval_X=features[stop_rows],
        eval_y=labels[stop_rows],
        eval_group=[group_sizes[stop_groups]],
        eval_at=[config.eval_at],
        callbacks=[lgb.early_stopping(config.early_stopping_rounds, verbose=False)],
    )
    return model


def fit_calibrator(scores: np.ndarray, enrolled: np.ndarray) -> LogisticRegression:
    """Platt scaling: a logistic curve from ranker score to enrolment.

    Platt scaling has two parameters, so it holds up on the few hundred enrolments a validation window
    has. Isotonic regression would fit steps to that noise.
    """
    if enrolled.sum() < MIN_CALIBRATION_ENROLMENTS:
        raise ValueError(f"only {int(enrolled.sum())} enrolments to calibrate on; need {MIN_CALIBRATION_ENROLMENTS}")
    return LogisticRegression(alpha=1e-4).fit(scores[:, None], enrolled)


def top_k_per_user(frame_users: np.ndarray, frame_items: np.ndarray, scores: np.ndarray, query_users: np.ndarray,
                   n_items: int, k: int) -> np.ndarray:
    """The ``k`` highest-scoring candidate items for each of ``query_users``, best first.

    A user with fewer than ``k`` candidates (a commercial customer has few eligible offers) is padded with -1.
    """
    row_of_user = np.full(query_users.max() + 1, -1)
    row_of_user[query_users] = np.arange(len(query_users))
    dense = np.zeros((len(query_users), n_items))
    is_candidate = np.zeros((len(query_users), n_items), dtype=bool)
    rows = row_of_user[frame_users]
    dense[rows, frame_items] = scores
    is_candidate[rows, frame_items] = True
    return top_k_unseen(dense, ~is_candidate, k)
