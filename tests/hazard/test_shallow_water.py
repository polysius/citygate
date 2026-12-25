"""Tests ported from XCOM123's FluidTests.cpp for the shallow-water solver."""

import numpy as np
import pytest

from citygate.hazard.shallow_water import ShallowWater, WaterSettings


def make_pool(width, height, level, cell_size=0.5, advect=True):
    """A pool with a wall all round it, filled to ``level`` over a flat bed at zero."""
    water = ShallowWater(WaterSettings(width, height, cell_size, advect=advect))
    walls = np.zeros((height, width), dtype=bool)
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
    water.set_solid(walls)
    water.fill_to_level(level)
    return water


def run(water, seconds, frame=1 / 60):
    for _ in range(round(seconds / frame)):
        water.step(frame)


def make_dam_break():
    """A closed channel with a tall dam of water at one end and a thin sheet over the rest."""
    water = ShallowWater(WaterSettings(100, 8, 0.5))
    walls = np.zeros((8, 100), dtype=bool)
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
    water.set_solid(walls)
    depth = np.full((8, 100), 0.1)
    depth[:, :20] = 5.0
    water.depth = np.where(walls, 0.0, depth)
    return water


# --- still water ---------------------------------------------------------------------------------


def test_still_water_stays_still():
    water = make_pool(40, 40, 2.0)

    run(water, 20)

    inside = water.surface_height()[1:-1, 1:-1]
    assert np.abs(inside - 2.0).max() < 1e-5
    assert np.abs(water.flow_u).max() < 1e-5 and np.abs(water.flow_v).max() < 1e-5


def test_still_water_over_an_uneven_bed_stays_still():
    water = make_pool(40, 40, 3.0)
    j, i = np.indices((40, 40))
    water.set_bed(0.4 * np.sin(0.5 * i) * np.cos(0.4 * j))
    water.fill_to_level(3.0)

    run(water, 20)

    assert np.abs(water.surface_height()[1:-1, 1:-1] - 3.0).max() < 1e-4


def test_a_partly_dry_lake_on_a_bumpy_slope_stays_at_rest():
    water = ShallowWater(WaterSettings(60, 12, 0.5))
    j, i = np.indices((12, 60))
    water.set_bed(0.08 * i + 0.3 * np.sin(0.7 * i) * np.cos(0.5 * j))
    water.fill_to_level(2.0)  # the high end of the slope is above the water and stays dry
    before = water.surface_height().copy()
    wet_before = water.is_wet().copy()

    run(water, 20)

    assert np.array_equal(water.is_wet(), wet_before)
    assert np.abs((water.surface_height() - before)[wet_before]).max() < 1e-3


# --- volume and waves ---------------------------------------------------------------------------------


def test_a_source_adds_and_takes_the_volume_asked_for():
    water = make_pool(40, 40, 1.0)
    before = water.total_volume()

    added = water.add_volume(10, 10, 3, 4.0)
    assert added == pytest.approx(4.0, abs=1e-3)
    assert water.total_volume() - before == pytest.approx(4.0, abs=1e-3)

    taken = water.add_volume(10, 10, 3, -2.5)
    assert taken == pytest.approx(-2.5, abs=1e-3)
    assert water.total_volume() - before == pytest.approx(1.5, abs=1e-3)

    too_much = water.add_volume(10, 10, 0.5, -1000.0)
    assert too_much > -1000.0 and water.depth.min() >= 0.0


def test_volume_is_conserved_in_a_closed_basin_while_waves_run_about_it():
    water = make_pool(60, 60, 2.0)
    before = water.total_volume()
    water.add_volume(15, 15, 2, 5.0)
    start = water.total_volume()
    assert start - before == pytest.approx(5.0, abs=1e-3)

    run(water, 30)

    assert water.total_volume() == pytest.approx(start, rel=1e-6)
    assert water.depth.min() >= 0.0


def test_waves_travel_at_the_speed_of_shallow_water():
    water = make_pool(400, 8, 2.0)  # a long closed channel
    # A small splash, a few centimetres high: a big one runs faster than sqrt(g d), as big waves do.
    water.add_volume(20, 2, 2, 0.8)

    run(water, 10)

    raised = np.flatnonzero(water.surface_height()[4, 1:-1] - 2.0 > 1e-4) + 1
    front = (raised.max() + 0.5) * 0.5
    expected = np.sqrt(9.81 * 2.0) * 10
    assert 0.85 * expected < front - 20 < 1.15 * expected


def test_a_splash_in_the_middle_of_a_square_pool_spreads_the_same_in_every_direction():
    water = make_pool(61, 61, 2.0)
    water.add_volume(15.25, 15.25, 1.5, 2.0)  # the middle of the middle cell

    run(water, 5)

    surface = water.surface_height()[1:-1, 1:-1]
    assert np.abs(surface - surface.T).max() < 1e-4  # symmetric about the diagonal
    assert np.abs(surface - surface[:, ::-1]).max() < 1e-4  # and about the middle


def test_big_time_steps_are_stable():
    water = make_pool(60, 60, 5.0)
    water.add_volume(15, 15, 2, 40.0)
    start = water.total_volume()

    run(water, 20, frame=1 / 30)
    assert 4.0 < water.surface_height()[~water.solid].max() < 6.0
    run(water, 5, frame=0.25)

    assert np.isfinite(water.depth).all() and water.surface_height()[~water.solid].max() < 7.0
    assert water.total_volume() == pytest.approx(start, rel=1e-6)


# --- dry ground, slopes and walls ----------------------------------------------------------------------


def test_a_dam_break_spreads_over_dry_ground_and_floods_it():
    water = ShallowWater(WaterSettings(100, 8, 0.5))
    walls = np.zeros((8, 100), dtype=bool)
    walls[0, :] = walls[-1, :] = walls[:, 0] = walls[:, -1] = True
    water.set_solid(walls)
    depth = np.zeros((8, 100))
    depth[1:7, 1:30] = 2.0  # a dam of water at the left; the rest is dry
    water.depth = depth
    volume = water.total_volume()
    assert not water.is_wet()[4, 80]

    run(water, 12)

    assert water.is_wet()[4, 80]  # the water has flooded the dry ground 40 m from the dam
    assert water.total_volume() == pytest.approx(volume, rel=1e-6)
    assert water.depth.min() >= 0.0


def test_a_dam_break_never_piles_the_water_higher_than_the_dam():
    water = make_dam_break()
    highest = 0.0

    for _ in range(15 * 60):
        water.step(1 / 60)
        highest = max(highest, water.surface_height()[~water.solid].max())

    assert highest < 5.0 + 1e-3


def test_water_runs_down_a_slope():
    water = ShallowWater(WaterSettings(60, 8, 0.5))
    j, i = np.indices((8, 60))
    water.set_bed(3.0 - 0.1 * i)
    walls = (j == 0) | (j == 7) | (i == 59)
    water.set_solid(walls)
    pond = np.zeros((8, 60))
    pond[1:7, 0:10] = 0.5  # a pond at the top of the slope
    water.depth = pond
    volume = water.total_volume()

    run(water, 30)

    low_half = water.depth[1:7, 30:59].sum() * 0.25
    assert low_half > 0.5 * volume * 0.5  # most of the water has run down
    assert water.total_volume() == pytest.approx(volume, rel=1e-6)
    assert water.depth.min() >= 0.0


def test_no_water_enters_a_wall():
    water = make_pool(400, 8, 2.0)
    walls = water.solid.copy()
    walls[:6, 200] = True  # a wall across the channel with a gap at the end
    water.set_solid(walls)
    water.add_volume(20, 2, 2, 10.0)

    run(water, 20)

    assert (water.depth[:6, 200] == 0.0).all()
    assert water.surface_height()[4, 220] - 2.0 > 1e-4  # some water gets round through the gap


def test_the_same_water_always_behaves_the_same_way():
    pools = [make_pool(50, 50, 2.0) for _ in range(2)]
    for water in pools:
        water.add_volume(12, 9, 2, 7.0)
        run(water, 8)

    assert np.array_equal(pools[0].depth, pools[1].depth)


# --- the open sea boundary ----------------------------------------------------------------------------------


def test_a_raised_boundary_pushes_water_into_the_basin_and_a_lowered_one_takes_it_back():
    water = ShallowWater(WaterSettings(40, 6, 100.0))
    sea = np.zeros((6, 40), dtype=bool)
    sea[:, 0] = True
    water.set_boundary(sea)
    water.fill_to_level(1.0)
    water.set_boundary_level(1.0)
    before = water.total_volume()

    water.set_boundary_level(2.0)
    for _ in range(2000):
        water.advance(water.stable_step())
    assert water.total_volume() > before + 0.5 * 40 * 6 * 100.0**2

    water.set_boundary_level(1.0)
    for _ in range(4000):
        water.advance(water.stable_step())
    assert water.total_volume() == pytest.approx(before, rel=0.02)


def test_the_boundary_cells_hold_the_level_set():
    water = ShallowWater(WaterSettings(10, 4, 100.0))
    sea = np.zeros((4, 10), dtype=bool)
    sea[:, 0] = True
    water.set_boundary(sea)
    water.set_boundary_level(1.5)

    water.step(60.0)

    assert np.allclose(water.depth[:, 0], 1.5)


# --- friction with the bed ----------------------------------------------------------------------------------


def make_flooding_channel(manning_n):
    """A metre of water at the west end of a kilometres-long channel of dry ground with one roughness."""
    water = ShallowWater(WaterSettings(100, 3, 100.0, drag=0.0))
    depth = np.zeros((3, 100))
    depth[:, :20] = 1.0
    water.depth = depth
    water.set_roughness(np.full(depth.shape, manning_n))
    return water


def test_rough_ground_slows_a_flood_without_losing_any_water():
    smooth, rough = make_flooding_channel(0.0), make_flooding_channel(0.1)
    volume = rough.total_volume()

    for water in (smooth, rough):
        water.step(600.0)

    reach = [np.flatnonzero(water.depth[1] > 0.05).max() for water in (smooth, rough)]
    assert reach[1] - 20 < 0.6 * (reach[0] - 20)
    assert rough.total_volume() == pytest.approx(volume, rel=1e-6)
    assert rough.depth.min() >= 0.0
