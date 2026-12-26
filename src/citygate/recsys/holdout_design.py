"""What a smaller or bigger offer holdout would cost and how precisely it would measure the offers.

A bigger holdout measures what the offers cause more precisely, and keeps more customers from enrolling, so
it leaves gas demand in the supply plan that the offers would have removed.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass


@dataclass(frozen=True)
class HoldoutDesign:
    one_in: int  # one customer in this many is held out
    holdout_customers: float  # expected, of the customers the offers are measured on
    holdout_enrolments: float  # expected enrolments those customers make on their own
    relative_standard_error: float  # one standard error of the uptake estimate, as a share of the estimate
    forgone_reduction_mmcf: float  # plan-year demand reduction lost by not showing them offers


def compare_holdouts(
    one_ins: Iterable[int],
    *,
    customers: int,
    offered_rate: float,
    holdout_rate: float,
    reduction_mmcf: float,
    offered_share: float,
) -> list[HoldoutDesign]:
    """Each holdout size, judged at the rates one run estimated.

    ``customers`` is the number of residential customers the offers are measured on, ``offered_rate`` and
    ``holdout_rate`` their enrolments per customer over the log. ``reduction_mmcf`` is what the programs
    remove in the plan year while ``offered_share`` of the residential customers are shown offers.

    The uptake estimate is the offered rate less the holdout rate, and its standard error is the two-sample
    binomial one, with both rates treated as shares of customers:

        sqrt(p_holdout (1 - p_holdout) / n_holdout + p_offered (1 - p_offered) / n_offered)

    ``ProgramLift.holdout_noise`` is smaller at the same holdout size (14% against 17% at 1 in 5 on seed 7).
    It counts only the holdout's term, as a count of rare events (no ``1 - p``), and leaves out the noise in
    the offered customers' rate. That second term is also why the error stops falling, and then rises, as the
    holdout takes customers from the offered side.

    Forgone reduction is the held-out customers times the extra enrolments the offers cause per customer
    shown them, times the MMcf one enrolment removes. Both of the last two come from the same plan-year
    totals, so their product is the reduction per share of customers shown offers, ``reduction_mmcf /
    offered_share``, and it applies to Massachusetts whatever the size of the measured sample.
    """
    extra_rate = offered_rate - holdout_rate
    designs = []
    for one_in in one_ins:
        if one_in < 2:
            raise ValueError(f"A holdout of 1 in {one_in} leaves no customer to show offers to")
        held_out_share = 1 / one_in
        holdout = customers * held_out_share
        offered = customers - holdout
        variance = holdout_rate * (1 - holdout_rate) / holdout + offered_rate * (1 - offered_rate) / offered
        designs.append(HoldoutDesign(
            one_in=one_in,
            holdout_customers=holdout,
            holdout_enrolments=holdout * holdout_rate,
            relative_standard_error=math.sqrt(variance) / extra_rate if extra_rate > 0 else math.inf,
            forgone_reduction_mmcf=reduction_mmcf * held_out_share / offered_share,
        ))
    return designs
