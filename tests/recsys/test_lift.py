import math

import pandas as pd
import pytest

from citygate.recsys.domain import in_holdout
from citygate.recsys.lift import estimate_lift

IDS = pd.Series([f"C{i:05d}" for i in range(1, 2_001)])
HOLDOUT = list(IDS[in_holdout(IDS)][:40])
OFFERED = list(IDS[~in_holdout(IDS)][:160])


def log(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["customer_id", "offer_id", "event", "ts"])


def customers(ids) -> pd.DataFrame:
    return pd.DataFrame({"customer_id": ids, "segment": "residential"})


def enrolments(ids) -> list[tuple]:
    return [(customer, "A", "enroll", "2026-03-01 00:00:00") for customer in ids]


def clicks(ids) -> list[tuple]:
    return [(customer, "A", "click", "2026-02-01 00:00:00") for customer in ids]


def test_lift_is_what_offered_customers_enrol_beyond_the_holdout_rate_per_click():
    # Holdout: 2 of 40 enrol (5%). Offered: 20 of 160 enrol, where 8 would have anyway, after 100 clicked offers.
    events = log(enrolments(HOLDOUT[:2]) + enrolments(OFFERED[:20]) + clicks(OFFERED[:100]))
    lift = estimate_lift(customers(HOLDOUT + OFFERED), events)
    assert lift.enrolments_per_click == pytest.approx((20 - 0.05 * 160) / 100)
    assert lift.participation.rate_control == pytest.approx(0.05)
    assert lift.participation.rate_treatment == pytest.approx(0.125)


def test_each_click_on_an_offer_counts_because_each_follows_a_showing():
    # Nobody held out enrols, so all 6 are extra. 20 customers click an offer and 10 of them click it again.
    events = log(enrolments(OFFERED[:6]) + clicks(OFFERED[:20]) + clicks(OFFERED[:10]))
    assert estimate_lift(customers(HOLDOUT + OFFERED), events).enrolments_per_click == pytest.approx(6 / 30)


def test_the_holdout_noise_is_one_standard_error_of_the_extra_enrolments():
    # Holdout: 4 of 40 enrol. Offered: 40 of 160 enrol, 16 expected anyway, so 24 extra.
    # sqrt(4) holdout enrolments, scaled by 160 / 40 offered per holdout customer, is 8: a third of 24.
    events = log(enrolments(HOLDOUT[:4]) + enrolments(OFFERED[:40]) + clicks(OFFERED[:100]))
    lift = estimate_lift(customers(HOLDOUT + OFFERED), events)
    assert lift.holdout_enrolments == 4
    assert (lift.offered_enrolments, lift.holdout_customers, lift.offered_customers) == (40, 40, 160)
    assert lift.holdout_noise == pytest.approx(8 / 24)


def test_a_lift_of_exactly_zero_has_no_noise_figure():
    # 7 of 10 and 252 of 360 enrol: the same rate, which 7 / 10 * 360 in floating point leaves a hair off 252.
    holdout, offered = list(IDS[in_holdout(IDS)][:10]), list(IDS[~in_holdout(IDS)][:360])
    events = log(enrolments(holdout[:7]) + enrolments(offered[:252]) + clicks(offered[:100]))
    lift = estimate_lift(customers(holdout + offered), events)
    assert lift.enrolments_per_click == 0
    assert lift.holdout_noise == math.inf


def test_offers_that_add_nothing_over_the_holdout_cause_nothing():
    events = log(enrolments(HOLDOUT[:4]) + enrolments(OFFERED[:4]) + clicks(OFFERED[:100]))
    assert estimate_lift(customers(HOLDOUT + OFFERED), events).enrolments_per_click == 0


def test_lift_needs_a_holdout_to_compare_with():
    events = log(enrolments(OFFERED[:4]) + clicks(OFFERED[:100]))
    with pytest.raises(ValueError, match="holdout"):
        estimate_lift(customers(OFFERED), events)


def test_commercial_customers_do_not_count_toward_residential_lift():
    events = log(enrolments(HOLDOUT[:2]) + enrolments(OFFERED[:20]) + clicks(OFFERED[:100]))
    sample = customers(HOLDOUT + OFFERED)
    shops = list(IDS[~in_holdout(IDS)][160:170])
    everyone = pd.concat([sample, customers(shops).assign(segment="commercial")])
    more = pd.concat([events, log(enrolments(shops) + clicks(shops))])
    assert estimate_lift(everyone, more).enrolments_per_click == estimate_lift(sample, events).enrolments_per_click


def test_estimate_recovers_what_the_generator_does_after_a_click(world):
    """The generator knows which enrolments a click led to; the estimator only sees the holdout comparison."""
    sample, _, events = world
    residential = sample.loc[sample["segment"] == "residential", "customer_id"]
    theirs = events[events["customer_id"].isin(residential)]
    enrolled_pairs = theirs[theirs["event"] == "enroll"].merge(
        theirs[theirs["event"] == "click"][["customer_id", "offer_id"]].drop_duplicates()
    )
    truth = len(enrolled_pairs) / (theirs["event"] == "click").sum()
    assert estimate_lift(sample, events).enrolments_per_click == pytest.approx(truth, rel=0.3)
