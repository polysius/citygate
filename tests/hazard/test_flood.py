import time

import pytest

from citygate.core.contracts import FloodImpact
from citygate.core.plan import plan_year
from citygate.graph.model import NodeRegistry
from citygate.graph.testing import run_node
from citygate.hazard import nodes, storm
from citygate.world.fleet import compressor_unit_ids, fleet_frame

INLAND_STATIONS = compressor_unit_ids()


def flood_description():
    registry = NodeRegistry()
    nodes.register(registry)
    return registry.find("hazard.flood")


def depths(surge_m: float) -> dict[str, float]:
    frame = storm.flood_depths(fleet_frame(), surge_m)
    return dict(zip(frame["asset_id"], frame["max_depth_m"], strict=True))


@pytest.fixture(scope="module")
def three_metre_surge() -> dict[str, float]:
    return depths(3.0)


def test_with_no_surge_no_site_floods():
    assert max(depths(0.0).values()) == 0.0


def test_a_three_metre_surge_floods_the_estuary_lng_plant(three_metre_surge):
    # LNG-A stands 0.85 m above sea level, so the sea at 3 m leaves about 2.15 m over it.
    assert three_metre_surge["LNG-A"] == pytest.approx(3.0 - 0.847, abs=0.15)


def test_the_inland_compressor_stations_stay_dry_in_a_three_metre_surge(three_metre_surge):
    assert all(three_metre_surge[unit] == 0.0 for unit in INLAND_STATIONS)
    assert three_metre_surge["STOR-1"] == 0.0


def test_the_harbor_lng_plant_on_higher_ground_stays_dry(three_metre_surge):
    assert three_metre_surge["LNG-B"] == 0.0  # 3.5 m up


def test_a_bigger_surge_leaves_more_water_at_a_flooded_site():
    assert depths(1.5)["LNG-A"] < depths(3.0)["LNG-A"] < depths(4.5)["LNG-A"]


def test_a_surge_lower_than_the_site_leaves_it_dry():
    assert depths(0.5)["LNG-A"] == 0.0  # 0.5 m of sea against a site 0.85 m up


def test_the_surge_ramps_up_holds_and_recedes_over_a_day():
    peak = 3.0

    assert storm.surge_level(0, peak) == 0.0
    assert 0 < storm.surge_level(storm.RAMP_UP_SECONDS / 2, peak) < peak
    assert storm.surge_level(storm.RAMP_UP_SECONDS + 1, peak) == pytest.approx(peak, abs=1e-3)
    assert storm.surge_level(storm.RAMP_UP_SECONDS + storm.HOLD_SECONDS / 2, peak) == peak
    assert 0 < storm.surge_level(storm.STORM_SECONDS - storm.RECEDE_SECONDS / 2, peak) < peak
    assert storm.surge_level(storm.STORM_SECONDS, peak) == pytest.approx(0.0, abs=1e-9)
    assert storm.STORM_SECONDS == 24 * 3600


def test_the_basin_starts_at_rest_with_only_the_estuary_wet():
    water = storm.build_basin()

    assert water.is_wet().any() and not water.is_wet().all()
    assert water.surface_height()[water.is_wet()].max() == pytest.approx(0.0)


# --- the node -------------------------------------------------------------------------------------------


def test_without_a_surge_the_storm_month_is_none_and_every_depth_is_zero(run_context):
    flood = run_node(flood_description(), run_context)["flood"]

    assert isinstance(flood, FloodImpact)
    assert flood.surge_m == 0.0 and flood.storm_month is None
    assert (flood.frame["max_depth_m"] == 0.0).all()
    assert sorted(flood.frame["asset_id"]) == sorted(fleet_frame()["asset_id"])


def test_a_surge_node_run_floods_lng_a_in_the_chosen_month_within_the_time_budget(run_context):
    started = time.perf_counter()
    flood = run_node(flood_description(), run_context, {"surge_m": 3.0, "storm_month_index": 4})["flood"]
    elapsed = time.perf_counter() - started

    assert flood.storm_month == plan_year(run_context.warehouse)[4]
    assert flood.storm_month.month == 1  # January, the default
    assert flood.frame.set_index("asset_id").loc["LNG-A", "max_depth_m"] > 1.0
    assert elapsed < 15, f"the flood node took {elapsed:.1f} s"
    assert run_context.warehouse.has_table("art_flood_impact")


def test_the_storm_month_follows_the_month_index(run_context):
    flood = run_node(flood_description(), run_context, {"surge_m": 3.0, "storm_month_index": 0})["flood"]

    assert flood.storm_month == plan_year(run_context.warehouse)[0]


def test_a_month_outside_the_plan_year_is_rejected(run_context):
    with pytest.raises(ValueError, match="storm_month_index"):
        run_node(flood_description(), run_context, {"surge_m": 3.0, "storm_month_index": 12})
