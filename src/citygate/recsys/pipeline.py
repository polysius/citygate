"""Train on the time split, compare the models on the test window, then refit and recommend.

Ported from two-stage-recsys src/commands/ranking.rs, with the same protocol:

1. Fit every retriever on train. Build candidates for the validation window from train history and
   train the ranker on them (early stopping on held-out users).
2. Refit every retriever on train + validation, build candidates for the test window from that history,
   and score them with the ranker. The test window is never used before this step.
3. To recommend, train a second ranker the same way on the test window, refit the retrievers on the
   whole log, and rank every customer's candidates with it.

``enroll_probability`` is the chance that showing a customer an offer causes an enrolment that would not
have happened otherwise: the calibrated chance they click it, times the extra enrolments each click
brought against the holdout (lift.py), times how this pair's conversion compares with the average click's
(conversion.py). Lift is measured on residential customers only, and commercial recommendations carry the
average figure per click.

Everything here is a pure function of data frames; the node adapter in nodes.py reads the warehouse.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from citygate.recsys.conversion import relative_conversion
from citygate.recsys.domain import COMMERCIAL, ENGAGED_RATING, offer_segment
from citygate.recsys.lift import ProgramLift, estimate_lift
from citygate.recsys.metrics import evaluate
from citygate.recsys.ranker import (
    RankerConfig,
    TrainedRanker,
    fit_calibrator,
    holdout_groups,
    top_k_per_user,
    train_ranker,
)
from citygate.recsys.ranking import Catalogue, Stage, build_stage
from citygate.recsys.registry import RETRIEVER_NAMES, RetrieverConfig, RetrieverSet, fit_retrievers
from citygate.recsys.retrieval import top_k_unseen
from citygate.recsys.table import (
    assert_no_time_leakage,
    engaged,
    factorize_events,
    pair_matrix,
    time_split,
)

TWO_STAGE = "two_stage_ranker"
MODEL_ORDER = (*RETRIEVER_NAMES, TWO_STAGE)


@dataclass(frozen=True)
class RecsysConfig:
    val_fraction: float = 0.1
    test_fraction: float = 0.1
    top_k: int = 10
    candidates_per_retriever: int = 25
    retrievers: RetrieverConfig = field(default_factory=RetrieverConfig)
    ranker: RankerConfig = field(default_factory=RankerConfig)
    # Windows the ranker learns from: the newest one (validation or test) and this many minus one before it.
    # One window has few enrolments; several give lambdarank and the calibrator more to go on.
    training_windows: int = 3


@dataclass(frozen=True)
class RecsysResult:
    recommendations: pd.DataFrame  # customer_id, offer_id, rank, score, enroll_probability
    metrics: pd.DataFrame  # model, recall_at_10, ndcg_at_10, mrr, coverage on the test window
    candidate_recall: float  # share of test-window engagements the test candidates contain
    ranker_trees: int
    lift: ProgramLift


def make_catalogue(customers: pd.DataFrame, offers: pd.DataFrame) -> Catalogue:
    """Customers are offered only the offers made for their segment (commercial rooftop units, or the rest)."""
    offer_is_commercial = np.array([offer_segment(c) == COMMERCIAL for c in offers["category"]])
    customer_is_commercial = (customers["segment"] == COMMERCIAL).to_numpy()
    return Catalogue(
        customers=customers.reset_index(drop=True),
        offers=offers.reset_index(drop=True),
        ineligible=customer_is_commercial[:, None] != offer_is_commercial[None, :],
    )


def fit_ranker(stages: list[Stage], config: RankerConfig, seed: int) -> TrainedRanker:
    """Train on the stages' labels, then calibrate click odds on the users held out of training.

    The same users are held out in every stage, so no calibration user ever trained the ranker.
    """
    n_users = max(int(stage.frame.query_users.max()) for stage in stages) + 1
    held_out_user = holdout_groups(n_users, config.holdout_fraction, seed)
    features = pd.concat([stage.features for stage in stages], ignore_index=True)
    labels = np.concatenate([stage.engaged for stage in stages])
    shown = np.concatenate([stage.shown for stage in stages])
    group_sizes = np.concatenate([stage.frame.group_sizes for stage in stages])
    held_out = np.concatenate([held_out_user[stage.frame.query_users] for stage in stages])

    model = train_ranker(features, labels, group_sizes, held_out, config, seed)
    # Only offers that were shown can tell how likely a shown offer is to be clicked.
    calibration_rows = np.repeat(held_out, group_sizes) & shown
    calibrator = fit_calibrator(model.predict(features[calibration_rows]), labels[calibration_rows])
    return TrainedRanker(model, calibrator)


def lagged_windows(
    log: pd.DataFrame, first_start: float, length: float, count: int
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """(history, window) pairs for ``count`` windows of ``length`` ms ending where the window at ``first_start`` begins.

    Window ``j`` covers ``[first_start - j * length, first_start - (j - 1) * length)`` and its history is
    everything before it, so each pair is a smaller replay of the real train-then-predict step.
    """
    pairs = []
    for lag in range(1, count + 1):
        start = first_start - lag * length
        history = log[log["timestamp"] < start]
        window = log[(log["timestamp"] >= start) & (log["timestamp"] < start + length)]
        if history.empty or window.empty:
            break
        pairs.append((history, window))
    return pairs


def _relevant_by_user(window: pd.DataFrame, blocked: np.ndarray, users: np.ndarray, n_items: int):
    """Users with something new to find in the window, and the sets of offers they engaged with."""
    positives = pair_matrix(window, blocked.shape[0], n_items, ENGAGED_RATING) & ~blocked
    in_stage = np.isin(np.arange(len(positives)), users)
    eval_users = np.nonzero(positives.any(axis=1) & in_stage)[0]
    return eval_users, [set(np.nonzero(positives[user])[0]) for user in eval_users]


def evaluate_models(
    retrievers: RetrieverSet, stage: Stage, ranker: TrainedRanker, window: pd.DataFrame, history: pd.DataFrame,
    catalogue: Catalogue, config: RecsysConfig,
) -> pd.DataFrame:
    """Metrics on the test window for each baseline, each retriever and the two-stage ranker."""
    k, n_items = config.top_k, catalogue.n_items
    eval_users, relevant = _relevant_by_user(window, stage.blocked, stage.frame.query_users, n_items)
    blocked = stage.blocked[eval_users]
    popularity = np.bincount(engaged(history, ENGAGED_RATING)["item"], minlength=n_items).astype(float)

    recommended = {
        name: top_k_unseen(retrievers.scores(name)[eval_users], blocked, k) for name in RETRIEVER_NAMES
    }
    scores = ranker.score(stage.features)
    ranked = top_k_per_user(stage.frame.users, stage.frame.items, scores, stage.frame.query_users, n_items, k)
    row_of_user = {user: row for row, user in enumerate(stage.frame.query_users)}
    recommended[TWO_STAGE] = ranked[[row_of_user[user] for user in eval_users]]

    rows = []
    for name in MODEL_ORDER:
        metrics = evaluate(recommended[name], relevant, popularity, [k])
        rows.append({
            "model": name,
            f"recall_at_{k}": metrics[f"recall@{k}"],
            f"ndcg_at_{k}": metrics[f"ndcg@{k}"],
            "mrr": metrics["mrr"],
            "coverage": metrics[f"coverage@{k}"],
        })
    return pd.DataFrame(rows)


def recommend(
    ranker: TrainedRanker, stage: Stage, catalogue: Catalogue, lift: ProgramLift, log: pd.DataFrame, k: int
) -> pd.DataFrame:
    """The top ``k`` offers for every customer in the stage, with the enrolments showing each one causes."""
    frame = stage.frame
    scores = ranker.score(stage.features)
    top = top_k_per_user(frame.users, frame.items, scores, frame.query_users, catalogue.n_items, k)
    score_of = pd.Series(scores, index=pd.MultiIndex.from_arrays([frame.users, frame.items]))
    users = np.repeat(frame.query_users, k)
    items = top.ravel()
    ranks = np.tile(np.arange(1, k + 1), len(frame.query_users))
    real = items >= 0  # a customer with fewer than k eligible offers gets fewer rows
    users, items, ranks = users[real], items[real], ranks[real]
    top_scores = score_of.loc[list(zip(users, items, strict=True))].to_numpy()
    conversion = relative_conversion(catalogue.customers, catalogue.offers, log, users, items)
    return pd.DataFrame({
        "customer_id": catalogue.customers["customer_id"].to_numpy()[users],
        "offer_id": catalogue.offers["offer_id"].to_numpy()[items],
        "rank": ranks,
        "score": top_scores,
        "enroll_probability": ranker.click_probability(top_scores) * lift.enrolments_per_click * conversion,
    })


def run_recsys(
    customers: pd.DataFrame, offers: pd.DataFrame, events: pd.DataFrame, seed: int, config: RecsysConfig | None = None
) -> RecsysResult:
    config = config or RecsysConfig()
    catalogue = make_catalogue(customers, offers)
    interactions = factorize_events(events, customers["customer_id"], offers["offer_id"])
    split = time_split(interactions.table, config.val_fraction, config.test_fraction)
    assert_no_time_leakage(split)
    end = interactions.table["timestamp"].max()

    def retrievers_for(history: pd.DataFrame) -> RetrieverSet:
        return fit_retrievers(
            interactions.n_users, interactions.n_items, engaged(history, ENGAGED_RATING), config.retrievers, seed
        )

    def stage_for(retrievers: RetrieverSet, history: pd.DataFrame, window) -> Stage:
        return build_stage(retrievers, history, window, catalogue, config.candidates_per_retriever, seed)

    def stages_for(pairs: list[tuple[pd.DataFrame, pd.DataFrame]]) -> list[Stage]:
        return [stage_for(retrievers_for(history), history, window) for history, window in pairs]

    extra = config.training_windows - 1
    val_length = split.test_start - split.val_start
    val_stages = stages_for(
        [(split.train, split.val), *lagged_windows(split.train, split.val_start, val_length, extra)]
    )
    evaluation_ranker = fit_ranker(val_stages, config.ranker, seed)

    test_history = pd.concat([split.train, split.val])
    test_retrievers = retrievers_for(test_history)
    test_stage = stage_for(test_retrievers, test_history, split.test)
    metrics = evaluate_models(
        test_retrievers, test_stage, evaluation_ranker, split.test, test_history, catalogue, config
    )

    # Recommend with a ranker trained on the newest windows, from retrievers that have seen everything.
    test_length = end + 1 - split.test_start
    production_stages = [
        test_stage,
        *stages_for(lagged_windows(test_history, split.test_start, test_length, extra)),
    ]
    production_ranker = fit_ranker(production_stages, config.ranker, seed)
    full_history = interactions.table
    serving_stage = stage_for(retrievers_for(full_history), full_history, None)
    lift = estimate_lift(customers, events)
    return RecsysResult(
        recommendations=recommend(production_ranker, serving_stage, catalogue, lift, full_history, config.top_k),
        metrics=metrics,
        candidate_recall=test_stage.candidate_recall,
        ranker_trees=int(evaluation_ranker.model.best_iteration_ or config.ranker.n_estimators),
        lift=lift,
    )
