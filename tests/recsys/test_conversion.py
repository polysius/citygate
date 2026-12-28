from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from citygate.core.settings import Settings
from citygate.recsys.conversion import relative_conversion
from citygate.recsys.synth import (
    _enrolment_after_click_probability,
    _people_offers_and_affinity,
    make_world,
    true_enrolment_probability,
)
from citygate.recsys.table import factorize_events
from citygate.recsys.uptake import shown_offers

SEED = 7


def positions(customers, offers, pairs):
    users = pd.Index(customers["customer_id"]).get_indexer(pairs["customer_id"])
    items = pd.Index(offers["offer_id"]).get_indexer(pairs["offer_id"])
    return users, items


def true_conversion(customers, offers, pairs) -> np.ndarray:
    """The simulator's chance that a click on the pair becomes an enrolment."""
    settings = Settings(data_dir=Path("."), seed=SEED)
    affinity = _people_offers_and_affinity(settings, len(customers), len(offers))[3]
    return _enrolment_after_click_probability(affinity[positions(customers, offers, pairs)])


def test_recommended_offers_convert_as_much_better_than_the_average_click_as_in_the_simulator(world, full_result):
    """The holdout gives the average over every click in the log. The offers the program shows suit their
    customers better than that average, and using it for them put the uptake a fifth or more too low.
    """
    customers, offers, events = world
    shown = shown_offers(full_result.recommendations, customers)
    log = factorize_events(events, customers["customer_id"], offers["offer_id"]).table
    users, items = positions(customers, offers, shown)
    estimated = relative_conversion(customers, offers, log, users, items)

    offered_clicks = events[(events["event"] == "click") & events["customer_id"].isin(shown["customer_id"])]
    average_click = true_conversion(customers, offers, offered_clicks).mean()
    click_chance = true_enrolment_probability(SEED, shown) / true_conversion(customers, offers, shown)
    simulated = np.average(true_conversion(customers, offers, shown), weights=click_chance) / average_click

    assert simulated > 1.2
    assert np.average(estimated, weights=click_chance) == pytest.approx(simulated, rel=0.15)


def test_commercial_pairs_keep_the_average(world):
    customers, offers, events = world
    log = factorize_events(events, customers["customer_id"], offers["offer_id"]).table
    shops = np.flatnonzero(customers["segment"] == "commercial")[:20]
    assert (relative_conversion(customers, offers, log, shops, np.arange(20)) == 1).all()


def test_with_too_few_enrolments_every_pair_counts_as_average():
    customers, offers, events = make_world(SEED, 50, 20)
    log = factorize_events(events, customers["customer_id"], offers["offer_id"]).table
    assert (relative_conversion(customers, offers, log, np.arange(50), np.zeros(50, dtype=int)) == 1).all()
