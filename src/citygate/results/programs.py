"""Write "Recommendations": the recommender scores, uptake and the holdout size."""

from __future__ import annotations

import math
from collections.abc import Sequence

import pandas as pd

from citygate.recsys.domain import HOLDOUT_ONE_IN
from citygate.recsys.holdout_design import HoldoutDesign, compare_holdouts
from citygate.recsys.lift import estimate_lift
from citygate.recsys.uptake import TOP_OFFERS, offered_customers, shown_offers
from citygate.recsys.uptake_study import recorded_uptake_check_markdown
from citygate.results.fmt import label_of, markdown_table
from citygate.results.readings import Tables, reference_figure

PROGRAMS_OFF = {"uptake_scale": "0"}
# The holdout sizes RESULTS compares, as one customer in so many, always including the current one.
HOLDOUT_SIZES = tuple(sorted({2, HOLDOUT_ONE_IN, 10, 20}))


def recsys_table(metrics: pd.DataFrame) -> str:
    rows = [
        [label_of(row.model), f"{row.recall_at_10:.4f}", f"{row.ndcg_at_10:.4f}", f"{row.coverage:.3f}"]
        for row in metrics.itertuples()
    ]
    return markdown_table(["Model", "Recall@10", "NDCG@10", "Catalogue coverage"], rows)


def ranker_sentence(metrics: pd.DataFrame) -> str:
    ndcg = metrics.set_index("model")["ndcg_at_10"]
    best = ndcg.idxmax()
    if best == "popularity":
        return "No model beats popularity on NDCG@10."
    lift = ndcg[best] / ndcg["popularity"] - 1
    return f"By NDCG@10 the best model is {label_of(best)}, {lift:.0%} above popularity."


def uptake_error_sentence(tables: Tables) -> str:
    """How far the estimated uptake is from the simulated one, both per offered customer in the sample."""
    customers = tables["dim_customer"]
    offered = len(offered_customers(customers))
    estimate = shown_offers(tables["art_recommendations"], customers)["enroll_probability"].sum() / offered
    truth = tables["eval_uptake_truth"]["true_enroll_probability"].sum() / offered
    error = estimate / truth - 1
    if round(abs(error), 2) == 0:
        verdict = "matches it"
    else:
        verdict = f"is {abs(error):.0%} {'above' if error > 0 else 'below'} it"
    lift = estimate_lift(customers, tables["fct_interactions"])
    holdout_count = f"{lift.holdout_enrolments} enrolment{'s' if lift.holdout_enrolments != 1 else ''}"
    noise = ""
    if math.isfinite(lift.holdout_noise):  # with no lift over the holdout there is no estimate to size
        noise = (
            f"; counting noise in those alone moves the estimate by about {lift.holdout_noise:.0%} "
            "(one standard error)"
        )
    return (
        f"Showing each offered customer their top {TOP_OFFERS} offers is estimated to cause {estimate:.2%} "
        "incremental enrolment (enrolments per offered customer). The simulator's own probabilities put it at "
        f"{truth:.2%}, so the estimate {verdict}. The estimate subtracts the holdout's own enrolment rate, which "
        f"rests on {holdout_count}{noise}.\n\n"
        # One world cannot tell a lean in the estimator from chance, so the recorded study over many worlds follows.
        f"{recorded_uptake_check_markdown()}"
    )


def holdout_section(baseline: Tables, programs_off: Tables | None) -> str:
    """What other holdout sizes would cost and how well they would measure. Empty when there is no run without
    programs to price gas with, or no lift to measure."""
    if programs_off is None:
        return ""
    lift = estimate_lift(baseline["dim_customer"], baseline["fct_interactions"])
    reduction = baseline["art_demand_adjustment"]["reduction_mmcf"].sum()
    reduction_removed = reduction - programs_off["art_demand_adjustment"]["reduction_mmcf"].sum()
    if not math.isfinite(lift.holdout_noise) or reduction_removed <= 0:
        return ""
    cost_added = (
        reference_figure(programs_off, "expected_cost_musd") - reference_figure(baseline, "expected_cost_musd")
    )
    if cost_added <= 0:
        # Gas the programs remove should cost money to buy back; a run where it did not cannot price the trade.
        return ""
    musd_per_mmcf = cost_added / reduction_removed
    customers = lift.holdout_customers + lift.offered_customers
    designs = compare_holdouts(
        HOLDOUT_SIZES,
        customers=customers,
        offered_rate=lift.offered_enrolments / lift.offered_customers,
        holdout_rate=lift.holdout_enrolments / lift.holdout_customers,
        reduction_mmcf=reduction,
        offered_share=lift.offered_customers / customers,
    )
    rows = [
        [
            f"1 in {design.one_in}" + (" (current)" if design.one_in == HOLDOUT_ONE_IN else ""),
            f"{design.holdout_customers:,.0f}",
            f"{design.relative_standard_error:.0%}",
            f"{design.forgone_reduction_mmcf:,.1f}",
            f"{design.forgone_reduction_mmcf * musd_per_mmcf:,.2f}",
        ]
        for design in designs
    ]
    header = ["Holdout", "Holdout customers", "Relative standard error", "Forgone reduction (MMcf a year)",
              "Value ($M a year)"]
    note = (
        f"Value prices the forgone gas at ${musd_per_mmcf * 1e6:,.0f} per MMcf, a linear approximation from two "
        f"runs, with and without programs. Customers and error are for the {customers:,} residential customers "
        "measured here, while the forgone gas is for all of Massachusetts; the rates are this run's own noisy "
        "estimates, and the binomial error leaves out how far the estimate moves from seed to seed. The error "
        "falls with the square root of the customers measured, so a utility measuring on all its residential "
        "customers would see a far smaller error at every size and could hold out a far smaller share. The "
        f"error at 1 in {HOLDOUT_ONE_IN} is larger than the counting noise quoted above because it also counts the "
        "noise in the offered customers' own rate."
    )
    lead = _holdout_lead(designs, musd_per_mmcf, reference_figure(baseline, "expected_cost_musd"))
    return "\n\n" + "\n\n".join(["### How big should the holdout be?", lead, markdown_table(header, rows), note])


def _holdout_lead(designs: Sequence[HoldoutDesign], musd_per_mmcf: float, plan_cost_musd: float) -> str:
    """The trade in one sentence: what the biggest holdout compared buys over the current one, and what it costs."""
    current = next(design for design in designs if design.one_in == HOLDOUT_ONE_IN)
    biggest = min(designs, key=lambda design: design.one_in)
    most_at_stake = biggest.forgone_reduction_mmcf * musd_per_mmcf
    return (
        f"Holding out 1 in {biggest.one_in} customers instead of 1 in {current.one_in} would move the uptake "
        f"estimate's relative standard error from {current.relative_standard_error:.0%} to "
        f"{biggest.relative_standard_error:.0%}, and forgo {biggest.forgone_reduction_mmcf:,.1f} MMcf of demand "
        f"reduction a year instead of {current.forgone_reduction_mmcf:,.1f}. The most at stake, "
        f"${most_at_stake:,.2f}M a year, compares with the plan's expected cost of ${plan_cost_musd:,.1f}M."
    )
