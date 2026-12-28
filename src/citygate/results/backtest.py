"""Write "Plans costed on the years that happened", the plan backtest."""

from __future__ import annotations

import pandas as pd

from citygate.decision.plan_backtest import OPTIMISED_TRENDED
from citygate.decision.planning import OPTIMISED, RULE_OF_THUMB
from citygate.results.fmt import cheaper_than, is_tie, markdown_table, month_name, served, signed_musd
from citygate.results.readings import SHARE_TOLERANCE

PLAN_BACKTEST_LABELS = {
    OPTIMISED: "Optimised plan, weather years as recorded",
    OPTIMISED_TRENDED: "Optimised plan, weather years trended",
    RULE_OF_THUMB: "Rule of thumb",
}


def plan_backtest_section(backtest: pd.DataFrame) -> str:
    """What the plans made for past plan years cost in those years."""
    costs = backtest.pivot(index="plan_start", columns="strategy", values="realised_cost_musd").sort_index()
    years = len(costs)
    intro = (
        f"Each of the {years} plan years starting {month_name(costs.index[0])} to {month_name(costs.index[-1])} "
        "is planned "
        "from the send-out, weather and citygate prices before it: the optimised plan on the weather years as "
        "recorded, the optimised plan on the weather years moved along their trend, and the rule of thumb on the "
        "recorded ones. Each plan's commitments are then costed on that year's actual residential and commercial "
        "send-out, from the real EIA totals, at its actual citygate prices. Only the no-surge state is costed, "
        "because no storm surge is recorded in these years."
    )
    filled = int(backtest.groupby("plan_start")["filled_price_months"].first().sum())
    if filled:
        intro += (
            " Where a month has no published citygate price, its value is interpolated from its neighbours "
            f"(months filled: {filled})."
        )
    return "\n\n".join([
        "#### Plans costed on the years that happened",
        intro,
        _realised_table(backtest, costs),
        f"{_trend_difference_sentence(costs)} {_rule_of_thumb_sentence(backtest, costs)}",
        _plan_backtest_limits(backtest, years),
    ])


def _realised_table(backtest: pd.DataFrame, costs: pd.DataFrame) -> str:
    cheapest = costs.sub(costs.min(axis=1), axis=0).map(is_tie)
    rows = []
    for name, label in PLAN_BACKTEST_LABELS.items():
        won = [str(pd.Timestamp(start).year) for start in costs.index[cheapest[name]]]
        rows.append([
            label,
            f"{costs[name].mean():,.1f}",
            served(backtest.loc[backtest["strategy"] == name, "served_fraction"].min()),
            f"{len(won)} of {len(costs)}: {', '.join(won)}" if won else f"0 of {len(costs)}",
        ])
    header = [
        "Strategy", "Mean realised cost ($M a plan year)", "Lowest share of a year's demand served",
        "Plan years with the lowest cost, by starting year",
    ]
    note = "Plans within $0.05M of the cheapest in a year share it."
    return f"{markdown_table(header, rows)}\n\n{note}"


def _trend_difference_sentence(costs: pd.DataFrame) -> str:
    difference = costs[OPTIMISED_TRENDED] - costs[OPTIMISED]
    cheaper = int(((difference < 0) & ~difference.map(is_tie)).sum())
    dearer = int(((difference > 0) & ~difference.map(is_tie)).sum())
    ties = len(costs) - cheaper - dearer
    tied = f", with {ties} the same to within $0.05M" if ties else ""
    largest = difference.abs().idxmax()
    return (
        f"On average over the {len(costs)} plan years the trended plan's realised cost was "
        f"{cheaper_than(-difference.mean(), costs[OPTIMISED].mean())} the as-recorded plan's. It was cheaper in "
        f"{cheaper} of the {len(costs)} years and dearer in {dearer}{tied}. Year by year the difference, trended less "
        f"as recorded, ran from {signed_musd(difference.min())} to {signed_musd(difference.max())}. The largest "
        f"single difference is in the plan year starting {month_name(largest)}; without that year the average "
        f"difference is {signed_musd(difference.drop(largest).mean())}."
    )


def _rule_of_thumb_sentence(backtest: pd.DataFrame, costs: pd.DataFrame) -> str:
    """How the as-recorded optimised plan did against the rule of thumb in the years that happened."""
    gap = costs[RULE_OF_THUMB].mean() - costs[OPTIMISED].mean()

    def lowest_served(strategy: str) -> str:
        return served(backtest.loc[backtest["strategy"] == strategy, "served_fraction"].min())

    return (
        f"The as-recorded optimised plan's realised cost was {cheaper_than(gap, costs[RULE_OF_THUMB].mean())} the "
        f"rule of thumb's on average, and in its worst year it served {lowest_served(OPTIMISED)} of demand against "
        f"{lowest_served(RULE_OF_THUMB)}."
    )


def _plan_backtest_limits(backtest: pd.DataFrame, years: int) -> str:
    limits = (
        f"These are {years} years, too few to separate a small difference from luck. Supply terms, capacity, "
        "overhaul jobs, surge states and efficiency programs have no history, so every year takes those of the "
        "current plan year, month by month. Costs are in each year's own prices with the current filed fees and "
        "penalty. The adjustments after the commitments see the whole year, which flatters every plan."
    )
    fewest, most = backtest["weather_years"].min(), backtest["weather_years"].max()
    if fewest < most:
        limits += f" The earliest plan years had as few as {fewest} weather years to replay, not {most}."
    widest_gap = backtest["relative_gap"].max()
    if widest_gap > SHARE_TOLERANCE:
        limits += (
            f" The solver stopped at its time limit on some fits, which may then cost up to {widest_gap:.2%} "
            "more than the best plan on their own scenarios."
        )
    return limits
