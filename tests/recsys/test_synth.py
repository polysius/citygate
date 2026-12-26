import math

import numpy as np
import pandas as pd
import pytest

from citygate.core.catalog import SOURCES_BY_NAME
from citygate.core.settings import Settings
from citygate.recsys import synth
from citygate.recsys.domain import CATEGORY_NAMES, in_holdout
from citygate.recsys.synth import LOG_END, generate, make_world, true_enrolment_probability

SOURCES = ("customers", "offers", "interactions")


def test_generator_is_deterministic_for_a_seed(tmp_path):
    first, second, other = (Settings(data_dir=tmp_path / name, seed=seed) for name, seed in
                            (("a", 5), ("b", 5), ("c", 6)))
    for settings in (first, second, other):
        generate(settings, n_customers=300, n_offers=40)
    for name in SOURCES:
        path = SOURCES_BY_NAME[name].path
        assert (first.data_dir / path).read_bytes() == (second.data_dir / path).read_bytes()
    assert (first.data_dir / SOURCES_BY_NAME["interactions"].path).read_bytes() != (
        other.data_dir / SOURCES_BY_NAME["interactions"].path).read_bytes()


def test_files_have_exactly_the_catalog_columns(tmp_path):
    settings = Settings(data_dir=tmp_path, seed=1)
    written = generate(settings, n_customers=200, n_offers=30)
    assert len(written) == 3
    for name in SOURCES:
        frame = pd.read_csv(tmp_path / SOURCES_BY_NAME[name].path)
        assert tuple(frame.columns) == SOURCES_BY_NAME[name].columns


def test_full_world_has_the_requested_shape(world):
    customers, offers, events = world
    assert len(customers) == 4_000 and len(offers) == 250
    assert abs((customers["segment"] == "residential").mean() - 0.9) < 0.02
    assert 80_000 <= len(events) <= 150_000
    assert set(offers["category"]) == set(CATEGORY_NAMES)
    assert set(events["event"]) == {"view", "click", "enroll"}
    assert pd.to_datetime(events["ts"]).max() <= pd.Timestamp(LOG_END) + pd.Timedelta(days=1)
    assert pd.to_datetime(events["ts"]).max() > pd.Timestamp("2026-08-01")


def test_customer_attributes_are_consistent(world):
    customers, _, _ = world
    residential = customers[customers["segment"] == "residential"]
    per_sqft = residential["annual_therms"] / residential["floor_area_sqft"]
    by_heating = per_sqft.groupby(residential["heating_system"]).median()
    assert by_heating["gas_plus_heat_pump"] < 0.6 * by_heating["gas_steam_boiler"]
    assert 700 < residential["annual_therms"].median() < 1_600
    commercial = customers[customers["segment"] == "commercial"]
    assert commercial["annual_therms"].median() > 3 * residential["annual_therms"].median()


def test_segments_never_cross_and_events_follow_launch_and_signup(world):
    customers, offers, events = world
    joined = events.merge(customers, on="customer_id").merge(offers, on="offer_id")
    assert ((joined["segment"] == "commercial") == (joined["category"] == "commercial_rtu")).all()
    ts = pd.to_datetime(joined["ts"])
    assert (ts >= pd.to_datetime(joined["launched_on"])).all()
    assert (ts >= pd.to_datetime(joined["signup_date"])).all()


def test_funnel_has_structure_and_enrolment_ends_the_pair(world):
    _, _, events = world
    clicks = (events["event"] == "click").sum()
    assert 0.15 < clicks / (events["event"] == "view").sum() < 0.45
    after = events.sort_values("ts").groupby(["customer_id", "offer_id"])["event"].agg(list)
    assert all("enroll" not in e[:-1] for e in after)


def _last_year_participation(customers, events) -> pd.Series:
    """For each residential customer, whether they enrolled in anything in the last 12 months of the log."""
    recent = pd.to_datetime(events["ts"]) > pd.Timestamp(LOG_END) - pd.Timedelta(days=365)
    enrolled = events.loc[recent & (events["event"] == "enroll"), "customer_id"]
    residential = customers.loc[customers["segment"] == "residential", "customer_id"]
    return pd.Series(residential.isin(enrolled).to_numpy(), index=residential.to_numpy())


def test_holdout_customers_are_never_shown_an_offer_yet_some_enrol(world):
    customers, _, events = world
    holdout = in_holdout(customers["customer_id"])
    assert 0.15 < holdout.mean() < 0.25
    theirs = events[in_holdout(events["customer_id"])]
    assert set(theirs["event"]) == {"enroll"}


def test_annual_participation_is_low_single_digit_and_showing_offers_adds_to_it(world):
    customers, _, events = world
    participated = _last_year_participation(customers, events)
    held_out = in_holdout(participated.index)
    base, offered = participated[held_out].mean(), participated[~held_out].mean()
    assert 0.005 < base < 0.03
    assert 0.025 < offered < 0.07
    assert offered > base + 0.01


def test_most_enrolments_of_offered_customers_come_through_a_click(world):
    _, _, events = world
    offered = events[~in_holdout(events["customer_id"])]
    kinds = offered.groupby(["customer_id", "offer_id"])["event"].agg(set)
    enrolled = kinds[[("enroll" in k) for k in kinds]]
    through_a_click = enrolled.map(lambda k: "click" in k).mean()
    assert 0.4 < through_a_click < 0.95  # the rest enrolled on their own


def test_same_seed_world_is_identical_across_calls():
    first, second = make_world(3, 150, 30), make_world(3, 150, 30)
    for a, b in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_true_enrolment_probability_is_click_chance_times_enrolment_after_a_click(monkeypatch):
    affinity = np.zeros((3, 10))
    affinity[1, 2] = 1.0
    monkeypatch.setattr(synth, "affinity_matrix", lambda rng, customers, offers: affinity)
    shown = pd.DataFrame({"customer_id": ["C00001", "C00002"], "offer_id": ["O0001", "O0003"]})

    truth = true_enrolment_probability(7, shown, n_customers=3, n_offers=10)

    # Log-odds of a click are -2.2 + 1.6 z and of enrolling after it -6 + z.
    average_taste = 1 / (1 + math.exp(2.2)) * 1 / (1 + math.exp(6.0))
    keen = 1 / (1 + math.exp(0.6)) * 1 / (1 + math.exp(5.0))
    assert truth == pytest.approx([average_taste, keen])


def test_true_enrolment_probability_rejects_an_offer_the_world_does_not_have():
    shown = pd.DataFrame({"customer_id": ["C00001"], "offer_id": ["O9999"]})
    with pytest.raises(ValueError, match="not in the simulated world"):
        true_enrolment_probability(7, shown, n_customers=3, n_offers=10)
