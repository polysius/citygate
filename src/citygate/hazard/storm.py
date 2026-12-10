"""A storm surge over the service territory, and the water it leaves at each asset site.

The bed is ``citygate.world.terrain.elevation_m`` on a grid of ``CELL_KM`` cells covering the
80 x 50 km territory. The sea lies west of x = 0: the westernmost column of cells is the open
boundary, held at the surge level, and the other three edges are closed. Water starts at rest at
mean sea level, so only the estuary (below sea level) is wet. The surge ramps up, holds and
recedes over a day of simulated time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from citygate.hazard.shallow_water import ShallowWater, WaterSettings
from citygate.world.terrain import HEIGHT_KM, WIDTH_KM, elevation_m

CELL_KM = 1.0
# Bed friction per second. The source's 0.02 is for game-scale rivers; over hours and kilometre cells it would
# damp the inflow to a crawl, so the surge uses a figure for open coastal flow.
DRAG_PER_SECOND = 0.002

HOUR = 3600.0
RAMP_UP_SECONDS = 6 * HOUR
HOLD_SECONDS = 6 * HOUR
RECEDE_SECONDS = 12 * HOUR
STORM_SECONDS = RAMP_UP_SECONDS + HOLD_SECONDS + RECEDE_SECONDS


def surge_level(seconds: float, surge_m: float) -> float:
    """The sea level at the western boundary ``seconds`` after the storm begins."""
    if seconds < RAMP_UP_SECONDS:
        return surge_m * _smoothstep(seconds / RAMP_UP_SECONDS)
    if seconds < RAMP_UP_SECONDS + HOLD_SECONDS:
        return surge_m
    receding = (seconds - RAMP_UP_SECONDS - HOLD_SECONDS) / RECEDE_SECONDS
    return surge_m * (1.0 - _smoothstep(min(receding, 1.0)))


def _smoothstep(fraction: float) -> float:
    return fraction * fraction * (3.0 - 2.0 * fraction)


@dataclass(frozen=True)
class Site:
    asset_id: str
    x_km: float
    y_km: float
    elevation_m: float


def build_basin() -> ShallowWater:
    """The territory at rest at mean sea level, with the sea as its western boundary."""
    width, height = round(WIDTH_KM / CELL_KM), round(HEIGHT_KM / CELL_KM)
    water = ShallowWater(WaterSettings(width, height, CELL_KM * 1000.0, drag=DRAG_PER_SECOND))
    centres_x = (np.arange(width) + 0.5) * CELL_KM
    centres_y = (np.arange(height) + 0.5) * CELL_KM
    water.set_bed(elevation_m(centres_x[None, :], centres_y[:, None]))
    water.fill_to_level(0.0)
    sea = np.zeros((height, width), dtype=bool)
    sea[:, 0] = True
    water.set_boundary(sea)
    water.set_boundary_level(0.0)
    return water


def max_site_depths(surge_m: float, sites: list[Site]) -> np.ndarray:
    """The deepest water above ground at each site, over a whole storm. Zero without a surge."""
    if surge_m <= 0.0:
        return np.zeros(len(sites))
    water = build_basin()
    columns = np.clip([int(s.x_km / CELL_KM) for s in sites], 0, water.settings.width - 1)
    rows = np.clip([int(s.y_km / CELL_KM) for s in sites], 0, water.settings.height - 1)
    ground = np.array([s.elevation_m for s in sites])
    deepest = np.zeros(len(sites))

    seconds = 0.0
    while seconds < STORM_SECONDS:
        dt = min(water.stable_step(), STORM_SECONDS - seconds)
        water.set_boundary_level(surge_level(seconds, surge_m))
        water.advance(dt)
        seconds += dt
        wet = water.depth[rows, columns] > water.settings.min_depth
        above_ground = water.surface_height()[rows, columns] - ground
        deepest = np.maximum(deepest, np.where(wet, np.maximum(above_ground, 0.0), 0.0))
    return deepest


def flood_depths(assets: pd.DataFrame, surge_m: float) -> pd.DataFrame:
    """``asset_id, max_depth_m`` for every asset in a frame with ``asset_id, x_km, y_km, elevation_m``."""
    sites = [Site(r.asset_id, r.x_km, r.y_km, r.elevation_m) for r in assets.itertuples()]
    depths = max_site_depths(surge_m, sites)
    return pd.DataFrame({"asset_id": [s.asset_id for s in sites], "max_depth_m": depths})
