"""What showing offers causes, measured against the customers who were never shown one.

The utility keeps a random holdout of customers out of all offers (``in_holdout``). They still enrol
now and then, on their own. Whatever the offered customers enrol in beyond that rate is what the offers
caused. An offer causes an enrolment through a click, so over the whole log

    extra enrolments per click = (offered customers' enrolments
                                  - holdout enrolments per customer x number of offered customers)
                                 / their clicks on offers

Each click counts, so two clicks on one offer are two, because each follows a separate showing and the
figure is applied to one showing. This is the average over every offer the log showed. conversion.py says
how a particular offer differs from it.

Only residential customers are compared, because only their demand reaches the supply plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from citygate.recsys.domain import RESIDENTIAL, in_holdout
from citygate.recsys.stats import ProportionResult, compare_proportions

PARTICIPATION_DAYS = 365
ALPHA = 0.05


@dataclass(frozen=True)
class ProgramLift:
    # Share of customers who enrolled in the log's last year: holdout (control) against offered (treatment).
    participation: ProportionResult
    enrolments_per_click: float  # extra enrolments each click on an offer brought, never negative
    # The holdout's own enrolments, which set the base rate subtracted. Few of them make the estimate noisy.
    holdout_enrolments: int
    offered_enrolments: int
    holdout_customers: int
    offered_customers: int
    # One standard error of the extra enrolments from counting noise in the holdout alone, as a share of them.
    holdout_noise: float


def estimate_lift(customers: pd.DataFrame, events: pd.DataFrame) -> ProgramLift:
    residential = customers.loc[customers["segment"] == RESIDENTIAL, "customer_id"]
    held_out = in_holdout(residential)
    holdout, offered = residential[held_out], residential[~held_out]
    if holdout.empty or offered.empty:
        raise ValueError("measuring lift needs residential customers both in the holdout and outside it")

    # A customer enrols in an offer once, however often the log repeats it.
    pairs = events.drop_duplicates(["customer_id", "offer_id", "event"])
    enrolments = pairs[pairs["event"] == "enroll"]
    clicks = int(((events["event"] == "click") & events["customer_id"].isin(offered)).sum())
    if clicks == 0:
        raise ValueError("no offered customer clicked an offer, so there is nothing to measure lift on")

    holdout_enrolments = int(enrolments["customer_id"].isin(holdout).sum())
    offered_enrolments = int(enrolments["customer_id"].isin(offered).sum())
    # Offered enrolments less what the holdout's rate predicts for them, with a whole-number numerator so that
    # offers that add nothing give exactly zero rather than a rounding leftover.
    extra = (offered_enrolments * len(holdout) - holdout_enrolments * len(offered)) / len(holdout)

    times = pd.to_datetime(events["ts"])
    last_year = times.max() - pd.Timedelta(days=PARTICIPATION_DAYS)
    recent = events.loc[(times > last_year) & (events["event"] == "enroll"), "customer_id"]
    participation = compare_proportions(holdout.isin(recent), offered.isin(recent), ALPHA)
    return ProgramLift(
        participation, enrolments_per_click=max(extra / clicks, 0.0), holdout_enrolments=holdout_enrolments,
        offered_enrolments=offered_enrolments, holdout_customers=len(holdout), offered_customers=len(offered),
        holdout_noise=_holdout_noise(holdout_enrolments, scale=len(offered) / len(holdout), extra=extra),
    )


def _holdout_noise(holdout_enrolments: int, *, scale: float, extra: float) -> float:
    """A count of n rare events varies by about sqrt(n); scaled up to the offered customers, that moves `extra`."""
    if extra <= 0:
        return math.inf
    return math.sqrt(holdout_enrolments) * scale / extra
