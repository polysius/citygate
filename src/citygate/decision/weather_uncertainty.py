"""How far the value of the stochastic solution and of perfect information move with the sample of weather years.

Both figures (see planning.value_weather_information) come from one sample of weather years. A bootstrap draws
that many years from the sample again, with replacement, solves the plans on each draw, and reports the range
the middle 90% of the draws fall in (a percentile interval).
"""

import numpy as np
import pandas as pd

from citygate.core.settings import DEFAULT_SEED
from citygate.decision.optimisation import (
    DEFAULT_RELATIVE_GAP,
    SupplyAssumptions,
    perfect_hindsight_outcome,
    solve_supply_plan,
)
from citygate.decision.planning import MEAN_WEATHER, OPTIMISED, PERFECT_WEATHER, plan_for_mean_weather

# On the real data's 30 weather years, 200 draws took 133 seconds of CPU time.
DEFAULT_RESAMPLES = 200
INTERVAL_SHARE = 0.90

# Amounts that would print as $0.0M.
SMALLEST_PRINTED_MUSD = 0.05

RESAMPLE_COLUMNS = ("resample", "stochastic_solution_value_musd", "perfect_information_value_musd", "relative_gap")


def bootstrap_weather_value(
    demand: np.ndarray,
    prices: np.ndarray,
    assumptions: SupplyAssumptions,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    time_limit_seconds: float | None = None,
) -> pd.DataFrame:
    """Both figures on each of ``resamples`` draws of the weather years of ``demand`` (``RESAMPLE_COLUMNS``).

    Each draw takes as many years as ``demand`` has, with replacement, and the optimised plan and the
    average-winter plan are solved again on it. ``relative_gap`` is the wider of the two fits' solver gaps.
    ``time_limit_seconds`` applies to each fit. The same seed gives the same draws, and the same figures as
    long as no fit is stopped by the time limit.

    The spread covers sampling of years from the same climate: which years happened to be in the sample. It does
    not cover a changing climate, or any error in the demand model, the prices, the surge probabilities or the
    supply model. A draw holds fewer distinct years than the sample, which the optimised plan can fit more
    closely, so the draws may lean to one side of the estimate. The interval is a rough guide to sampling spread,
    not an exact 90% confidence interval.
    """
    # Foresight plans each year on its own, so a year costs the same in every draw and is solved once.
    foresight_costs = np.array(
        [perfect_hindsight_outcome(year, prices, assumptions).total_cost_musd for year in demand]
    )
    rng = np.random.default_rng(seed)
    rows = []
    for resample in range(resamples):
        drawn = rng.integers(len(demand), size=len(demand))
        optimised = solve_supply_plan(demand[drawn], prices, assumptions, time_limit_seconds=time_limit_seconds)
        mean_fit, mean_on_every_year = plan_for_mean_weather(demand[drawn], prices, assumptions, time_limit_seconds)
        rows.append((
            resample,
            mean_on_every_year.expected_cost_musd - optimised.expected_cost_musd,
            optimised.expected_cost_musd - float(foresight_costs[drawn].mean()),
            max(optimised.relative_gap, mean_fit.relative_gap),
        ))
    return pd.DataFrame(rows, columns=list(RESAMPLE_COLUMNS))


def percentile_interval(values: pd.Series) -> tuple[float, float]:
    """The range the middle ``INTERVAL_SHARE`` of the values fall in."""
    tail = (1 - INTERVAL_SHARE) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return float(low), float(high)


def weather_uncertainty_sentences(weather_information: pd.DataFrame, resampled: pd.DataFrame) -> str:
    """Markdown for RESULTS: the interval of each figure, and what the solver gaps allow.

    ``weather_information`` is the run's art_weather_information and ``resampled`` comes from
    bootstrap_weather_value on the same run's inputs.
    """
    plans = weather_information.set_index("plan")
    optimised_cost = plans.loc[OPTIMISED, "expected_cost_musd"]
    stochastic_value = plans.loc[MEAN_WEATHER, "expected_cost_musd"] - optimised_cost
    information_value = optimised_cost - plans.loc[PERFECT_WEATHER, "expected_cost_musd"]
    intervals = (
        f"These two figures come from one sample of weather years. Drawing that many years from it again with "
        f"replacement, {len(resampled)} times, and solving the plans on each draw, "
        f"{INTERVAL_SHARE:.0%} of the draws put the value of the stochastic solution "
        f"{_between(resampled['stochastic_solution_value_musd'])} (estimate {_musd(stochastic_value)}) and the "
        f"expected value of perfect information {_between(resampled['perfect_information_value_musd'])} "
        f"(estimate {_musd(information_value)}). This spread covers which years of the same climate were sampled. "
        f"It does not cover a changing climate or errors in the model. Treat the ranges as rough, because each draw "
        f"repeats some years and leaves others out."
    )
    return f"{intervals}\n\n{_gap_sentences(plans, resampled)}"


def _gap_sentences(plans: pd.DataFrame, resampled: pd.DataFrame) -> str:
    """What the solver's gaps allow in the estimates and in the draws."""
    # Runs made before the gap was stored lack the column, or hold nulls where the warehouse added it later.
    if "relative_gap" not in plans or plans.loc[[OPTIMISED, MEAN_WEATHER], "relative_gap"].isna().any():
        return "This run did not store the solver gaps of these two plans." + _draw_gap_sentence(resampled)

    optimised_gap = float(plans.loc[OPTIMISED, "relative_gap"])
    mean_gap = float(plans.loc[MEAN_WEATHER, "relative_gap"])
    sentences = []
    if optimised_gap > 0:
        cost = float(plans.loc[OPTIMISED, "expected_cost_musd"])
        sentences.append(
            f"The solver's time limit stopped the optimised plan's fit within {optimised_gap:.3%} (about "
            f"{_musd(optimised_gap * cost)}) of the optimum, so the value of the stochastic solution may be up to "
            f"that much higher, and the value of perfect information up to that much lower."
        )
    if mean_gap > 0:
        sentences.append(
            f"The time limit also stopped the fit for an average winter, with a gap of {mean_gap:.3%}. That gap "
            f"does not bound how far the value of the stochastic solution would move with a better fit."
        )
    if not sentences:
        sentences.append(
            f"The solver closed the fits of both plans to within {DEFAULT_RELATIVE_GAP * 100:.4f}% of their "
            f"optimum."
        )
    return " ".join(sentences) + _draw_gap_sentence(resampled)


def _draw_gap_sentence(resampled: pd.DataFrame) -> str:
    widest = float(resampled["relative_gap"].max())
    if widest == 0:
        return ""
    return f" The time limit stopped some fits of the draws early, with gaps up to {widest:.3%}."


def _between(values: pd.Series) -> str:
    low, high = percentile_interval(values)
    return f"between {_musd(low)} and {_musd(high)}"


def _musd(amount: float) -> str:
    return "less than $0.1M" if abs(amount) < SMALLEST_PRINTED_MUSD else f"${amount:,.1f}M"
