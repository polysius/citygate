"""Is the uptake estimate off from the simulator's truth, or only noisy?

RESULTS.md compares one run, at seed 7, with the truth. This repeats that comparison over many simulated
worlds of full size:

    OMP_NUM_THREADS=1 uv run python -m citygate.recsys.uptake_study 1 100

and ``RECORDED_STUDY`` holds what it printed. The estimator was chosen while looking at the first
``SEEDS_SEEN_WHEN_CHOOSING`` worlds, so ``RECORDED_UNSEEN_STUDY`` holds the same summary over the rest
(``main(11, 100)`` prints it). Run both again after a change to the simulator, the ranker or the estimator,
because the recorded figures do not update themselves. ``citygate results`` prints them and does not rerun
the study, which takes about 20 minutes.
"""

from __future__ import annotations

import math
import statistics
import sys
from collections.abc import Sequence
from dataclasses import dataclass

from citygate.recsys.pipeline import run_recsys
from citygate.recsys.synth import make_world, true_enrolment_probability
from citygate.recsys.uptake import offered_customers, shown_offers

# A mean gap this many standard errors from zero is called different from zero (about a 5% test).
DISTINGUISHABLE_AT = 2.0


@dataclass(frozen=True)
class SeedResult:
    """One world: incremental enrolment per offered customer, as estimated and as the simulator has it."""

    seed: int
    estimate: float
    truth: float


@dataclass(frozen=True)
class StudySummary:
    seeds: int
    mean_estimate: float
    mean_truth: float
    gap_standard_error: float  # of the mean of (estimate - truth)
    gap_spread: float  # standard deviation of (estimate - truth) from one world to the next
    seeds_below: int  # worlds where the estimate came out under the truth


RECORDED_STUDY = StudySummary(
    seeds=100,
    mean_estimate=0.011955,
    mean_truth=0.012422,
    gap_standard_error=0.000247,
    gap_spread=0.002471,
    seeds_below=57,
)

# The estimator was chosen while looking at seeds 1 to 10, so those worlds are not a fair test of it.
SEEDS_SEEN_WHEN_CHOOSING = 10

RECORDED_UNSEEN_STUDY = StudySummary(
    seeds=90,
    mean_estimate=0.011923,
    mean_truth=0.012356,
    gap_standard_error=0.000253,
    gap_spread=0.002401,
    seeds_below=51,
)


def study_seed(seed: int) -> SeedResult:
    customers, offers, events = make_world(seed)
    recommendations = run_recsys(customers, offers, events, seed=seed).recommendations
    shown = shown_offers(recommendations, customers)
    offered = len(offered_customers(customers))
    truth = true_enrolment_probability(seed, shown)
    return SeedResult(seed, float(shown["enroll_probability"].sum() / offered), float(truth.sum() / offered))


def summarise(results: Sequence[SeedResult]) -> StudySummary:
    if len(results) < 2:
        raise ValueError("a spread needs at least two seeds")
    gaps = [result.estimate - result.truth for result in results]
    spread = statistics.stdev(gaps)
    return StudySummary(
        seeds=len(results),
        mean_estimate=statistics.fmean(result.estimate for result in results),
        mean_truth=statistics.fmean(result.truth for result in results),
        gap_standard_error=spread / math.sqrt(len(results)),
        gap_spread=spread,
        seeds_below=sum(gap < 0 for gap in gaps),
    )


def _relative_gap(study: StudySummary) -> float:
    return (study.mean_estimate - study.mean_truth) / study.mean_truth


def uptake_check_sentences(study: StudySummary) -> str:
    """How far the uptake estimate is from the truth over the worlds of ``study``."""
    gap = study.mean_estimate - study.mean_truth
    relative = abs(gap) / study.mean_truth
    side = "below" if gap < 0 else "above"
    if abs(gap) > DISTINGUISHABLE_AT * study.gap_standard_error:
        verdict = (
            "That is more than two standard errors from zero, so the estimate still leans "
            f"{'low' if gap < 0 else 'high'}."
        )
    else:
        verdict = (
            "That is within two standard errors of zero, so these runs do not show that the estimate leans, "
            "though they cannot rule out a small lean."
        )
    return (
        f"On average the estimate was {study.mean_estimate:.2%} and the simulator's figure {study.mean_truth:.2%}, "
        f"so the estimate was {relative:.1%} {side} it, with a standard error of "
        f"{study.gap_standard_error / study.mean_truth:.1%}. {verdict} In a single world the gap varies much more: "
        f"its standard deviation is {study.gap_spread / study.mean_truth:.0%} of the simulator's figure, and the "
        f"estimate came out low in {study.seeds_below} of the {study.seeds} worlds."
    )


def recorded_uptake_check_markdown() -> str:
    """The markdown RESULTS.md prints: the recorded study, how to run it and its test on unseen worlds."""
    seeds = RECORDED_STUDY.seeds
    return (
        "The holdout gives the extra enrolments per click over every offer customers were shown. The offers "
        "the program picks are clicked more often than those, so the estimate also lets a click on them lead to "
        "an enrolment more often, by an amount learned from which clicked offers enrolled.\n\n"
        f"One world says little, so the comparison was repeated on {seeds} simulated worlds by "
        f"`uv run python -m citygate.recsys.uptake_study 1 {seeds}`. That study takes about 20 minutes, so its "
        "figures are recorded in the code, and `citygate results` prints them without running it again. "
        f"{uptake_check_sentences(RECORDED_STUDY)} {_unseen_sentence(RECORDED_UNSEEN_STUDY)}"
    )


def _unseen_sentence(unseen: StudySummary) -> str:
    """The estimator was chosen on the first worlds, so the rest are the fair test of it."""
    gap = _relative_gap(unseen)
    return (
        f"The estimator was chosen while looking at the first {SEEDS_SEEN_WHEN_CHOOSING} of these worlds; on the "
        f"other {unseen.seeds} alone it was {abs(gap):.1%} {'below' if gap < 0 else 'above'} the simulator's figure."
    )


def main(first: int, last: int) -> None:
    results = []
    for seed in range(first, last + 1):
        result = study_seed(seed)
        print(f"seed {seed}: estimate {result.estimate:.6f} truth {result.truth:.6f}", flush=True)
        results.append(result)
    summary = summarise(results)
    print(summary)
    print(uptake_check_sentences(summary))


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
