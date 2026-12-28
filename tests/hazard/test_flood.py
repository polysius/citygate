import itertools

import numpy as np
import pytest

from citygate.core.contracts import FloodImpact
from citygate.core.plan import plan_year
from citygate.graph.model import NodeRegistry
from citygate.graph.testing import run_node
from citygate.hazard import nodes, storm
from citygate.world.fleet import compressor_unit_ids, fleet_frame
from tests.timing import stopwatch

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
    # LNG-A stands 0.85 m above sea level, 2 km up the estuary channel, so it follows the sea closely.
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


def test_the_surge_rises_to_one_peak_and_recedes_over_a_tidal_cycle():
    peak, pulse = 3.0, storm.SURGE_SECONDS
    rising = [storm.surge_level(pulse / 2 * f, peak) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]

    assert pulse == pytest.approx(12.4 * 3600)
    assert rising[0] == 0.0 and rising[-1] == pytest.approx(peak)
    assert rising == sorted(rising)
    for seconds in (0.1 * pulse, 0.3 * pulse):
        assert storm.surge_level(pulse - seconds, peak) == pytest.approx(storm.surge_level(seconds, peak))
    assert storm.surge_level(pulse, peak) == pytest.approx(0.0, abs=1e-9)
    assert storm.surge_level(pulse + 3600, peak) == 0.0
    assert pulse < storm.STORM_SECONDS  # water already on the move is followed after the sea has gone down


def bathtub_depth(surge_m: float, asset_id: str) -> float:
    """The depth if the sea simply filled the land to the surge level."""
    ground = fleet_frame().set_index("asset_id").loc[asset_id, "elevation_m"]
    return max(surge_m - ground, 0.0)


def test_water_does_not_have_time_to_fill_the_harbor_site_up_to_the_sea_level():
    # LNG-B is 6 km from the coast, on 3.5 m of rising ground. A 5 m peak that lasts a few hours
    # cannot push through the 1.5 m a bathtub fill would leave there.
    assert depths(5.0)["LNG-B"] < bathtub_depth(5.0, "LNG-B") - 0.5


def test_no_site_floods_deeper_than_a_bathtub_fill_would_leave_it():
    for surge_m in (1.0, 2.0, 3.0, 5.0):
        flooded = depths(surge_m)
        assert all(flooded[a] <= bathtub_depth(surge_m, a) + 0.05 for a in flooded)


def test_every_site_floods_at_least_as_deep_as_under_a_smaller_surge():
    surges = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
    by_surge = [depths(surge_m) for surge_m in surges]

    for lower, higher in itertools.pairwise(by_surge):
        assert all(higher[a] >= lower[a] for a in lower)


def test_the_basin_keeps_every_drop_when_the_sea_is_closed_off():
    water = storm.build_basin()
    water.set_boundary(np.zeros_like(water.solid))
    water.add_volume(10_000, 20_000, 5_000, 5e7)
    volume = water.total_volume()

    water.step(6 * 3600)

    assert water.total_volume() == pytest.approx(volume, rel=1e-6)
    assert water.depth.min() >= 0.0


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
    with stopwatch() as timing:
        flood = run_node(flood_description(), run_context, {"surge_m": 3.0, "storm_month_index": 4})["flood"]

    assert flood.storm_month == plan_year(run_context.warehouse)[4]
    assert flood.storm_month.month == 1  # January, the default
    assert flood.frame.set_index("asset_id").loc["LNG-A", "max_depth_m"] > 1.0
    # The node took 0.6 s of CPU when this budget was set; about 3 times that.
    assert timing.cpu_seconds < 2, f"the flood node took {timing.cpu_seconds:.1f} s of CPU"
    assert run_context.warehouse.has_table("art_flood_impact")


def test_the_storm_month_follows_the_month_index(run_context):
    flood = run_node(flood_description(), run_context, {"surge_m": 3.0, "storm_month_index": 0})["flood"]

    assert flood.storm_month == plan_year(run_context.warehouse)[0]


def test_a_month_outside_the_plan_year_is_rejected(run_context):
    with pytest.raises(ValueError, match="storm_month_index"):
        run_node(flood_description(), run_context, {"surge_m": 3.0, "storm_month_index": 12})
