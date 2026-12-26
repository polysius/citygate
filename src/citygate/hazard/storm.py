"""A storm surge over the service territory, and the water it leaves at each asset site.

The bed is ``citygate.world.terrain.elevation_m`` on a grid of ``CELL_KM`` cells covering the
80 x 50 km territory. The sea lies west of x = 0: the westernmost column of cells is the open
boundary, and the other three edges are closed. Water starts at rest at mean sea level, so only
the estuary (below sea level) is wet.

The sea follows a finite storm-tide hydrograph, so water has to travel inland while the sea is
still high and a site does not simply fill up to the peak. Its assumptions:

* Shape: a raised cosine, ``peak * sin^2(pi t / T)``. It rises smoothly from still water, has one
  peak halfway and recedes the same way it rose.
* Duration T: 12.4 hours, one semidiurnal tidal cycle. A Massachusetts nor'easter does its damage
  when its surge rides a high tide, so the sea is above half its peak for only about 6 hours.
* Friction: Manning's n of 0.025 for the sea and estuary bed (open water) and 0.1 for land
  (developed and marsh ground), the usual values in two-dimensional flood models.

The run goes on for ``SETTLE_SECONDS`` after the sea is down, because water already on land is
still moving inland.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from citygate.hazard.shallow_water import ShallowWater, WaterSettings
from citygate.world.terrain import HEIGHT_KM, WIDTH_KM, elevation_m

CELL_KM = 1.0
HOUR = 3600.0
SURGE_SECONDS = 12.4 * HOUR
SETTLE_SECONDS = 6 * HOUR
STORM_SECONDS = SURGE_SECONDS + SETTLE_SECONDS
SEA_MANNING_N = 0.025
LAND_MANNING_N = 0.1

# ASSUMPTION of the twin, not a measured return-level curve: the chance that the plan year's storm
# season brings a storm surge of each height (metres). The rest of the probability is no damaging surge.
SURGE_STATE_PROBABILITIES = {1.0: 0.10, 2.0: 0.03, 3.0: 0.01}


def surge_state_probabilities(flood_risk_scale: float = 1.0) -> dict[float, float]:
    """``{surge_m: probability}`` including no surge (0 m), with every surge's chance multiplied by the scale."""
    largest_scale = 1.0 / sum(SURGE_STATE_PROBABILITIES.values())
    if not 0.0 <= flood_risk_scale <= largest_scale:
        raise ValueError(f"flood_risk_scale must be 0 to {largest_scale:.2f}, got {flood_risk_scale}")
    surges = {surge: chance * flood_risk_scale for surge, chance in SURGE_STATE_PROBABILITIES.items()}
    return {0.0: max(1.0 - sum(surges.values()), 0.0), **surges}


def surge_level(seconds: float, surge_m: float) -> float:
    """The sea level at the western boundary ``seconds`` after the storm begins."""
    if seconds >= SURGE_SECONDS:
        return 0.0
    return surge_m * float(np.sin(np.pi * seconds / SURGE_SECONDS)) ** 2


@dataclass(frozen=True)
class Site:
    asset_id: str
    x_km: float
    y_km: float
    elevation_m: float


def build_basin() -> ShallowWater:
    """The territory at rest at mean sea level, with the sea as its western boundary."""
    width, height = round(WIDTH_KM / CELL_KM), round(HEIGHT_KM / CELL_KM)
    # Manning friction is the only friction here, so the solver's linear drag is off.
    water = ShallowWater(WaterSettings(width, height, CELL_KM * 1000.0, drag=0.0))
    centres_x = (np.arange(width) + 0.5) * CELL_KM
    centres_y = (np.arange(height) + 0.5) * CELL_KM
    water.set_bed(elevation_m(centres_x[None, :], centres_y[:, None]))
    water.set_roughness(np.where(water.bed < 0.0, SEA_MANNING_N, LAND_MANNING_N))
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
    return np.array(_simulate_storm(surge_m, tuple(sites)))


# A storm takes about half a second and every run asks for the same few surges at the same sites.
@lru_cache(maxsize=32)
def _simulate_storm(surge_m: float, sites: tuple[Site, ...]) -> tuple[float, ...]:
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
    return tuple(deepest.tolist())


def flood_depths(assets: pd.DataFrame, surge_m: float) -> pd.DataFrame:
    """``asset_id, max_depth_m`` for every asset in a frame with ``asset_id, x_km, y_km, elevation_m``."""
    sites = [Site(r.asset_id, r.x_km, r.y_km, r.elevation_m) for r in assets.itertuples()]
    depths = max_site_depths(surge_m, sites)
    return pd.DataFrame({"asset_id": [s.asset_id for s in sites], "max_depth_m": depths})
