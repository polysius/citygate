import pandas as pd

from citygate.core.catalog import SOURCES_BY_NAME
from citygate.core.settings import Settings
from citygate.recsys.domain import CATEGORY_NAMES
from citygate.recsys.synth import LOG_END, generate, make_world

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


def test_funnel_has_structure_enrolment_follows_click_and_ends_the_pair(world):
    _, _, events = world
    kinds = events.groupby(["customer_id", "offer_id"])["event"].agg(set)
    assert all("click" in k for k in kinds if "enroll" in k)
    clicks = (events["event"] == "click").sum()
    assert 0.15 < clicks / (events["event"] == "view").sum() < 0.45
    after = events.sort_values("ts").groupby(["customer_id", "offer_id"])["event"].agg(list)
    assert all("enroll" not in e[:-1] for e in after)


def test_same_seed_world_is_identical_across_calls():
    first, second = make_world(3, 150, 30), make_world(3, 150, 30)
    for a, b in zip(first, second, strict=True):
        pd.testing.assert_frame_equal(a, b)
