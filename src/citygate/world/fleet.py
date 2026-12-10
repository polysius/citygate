"""The utility's supply assets and the contract terms it has filed.

Pipeline gas reaches the citygate through three compressor stations, each driven by
four gas turbine units. Two coastal LNG plants supply peaking gas, and one storage
field holds working gas. An asset's ``capacity_share`` is the part of its resource's
contracted capacity that is lost while the asset is down.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from citygate.core.settings import Settings
from citygate.world.terrain import elevation_m

GENERATOR_VERSION = 1


@dataclass(frozen=True)
class Site:
    station: str
    kind: str
    resource: str
    x_km: float
    y_km: float


COMPRESSOR_STATIONS = (
    Site("North compressor station", "compressor_unit", "pipeline", 38.0, 42.0),
    Site("Central compressor station", "compressor_unit", "pipeline", 27.0, 24.0),
    Site("South compressor station", "compressor_unit", "pipeline", 60.0, 8.0),
)
UNITS_PER_STATION = 4

# Peaking plants sit on the coast, where LNG ships unload; one is in the estuary's low ground.
PEAKING_SHARES = {"LNG-A": 0.6, "LNG-B": 0.4}
PEAKING_SITES = {
    "LNG-A": Site("Estuary LNG plant", "lng_peaking", "peaking", 2.0, 16.0),
    "LNG-B": Site("Harbor LNG plant", "lng_peaking", "peaking", 6.0, 35.0),
}
STORAGE_SITE = Site("Inland storage field", "storage_field", "storage", 45.0, 12.0)

# The contracted resources, as the gas supply plan filing states them. The docs module writes
# these into the filing and reads them back; the optimiser only ever sees what was read back.
# Sized as forecast-to-decision sizes them from expected demand (see its m2_assumptions.json).
FILED_SUPPLY_TERMS: dict[str, float] = {
    "pipeline_capacity_mmcf": 32_500.0,
    "storage_capacity_mmcf": 28_300.0,
    "peaking_capacity_mmcf": 3_250.0,
    "pipeline_min_take_fraction": 0.3,
    "storage_injection_fee_per_mcf": 0.15,
    "storage_withdrawal_fee_per_mcf": 0.10,
    "peaking_price_multiple": 2.0,
    "peaking_standby_fee_musd": 2.0,
    "unserved_penalty_per_mcf": 60.0,
    "surplus_resale_fraction": 0.5,
}


def compressor_unit_ids() -> list[str]:
    """The ids of the turbine units in service, which the sensor and vision generators key on."""
    ids = []
    for site in COMPRESSOR_STATIONS:
        prefix = "CS-" + site.station.split()[0][0]
        ids.extend(f"{prefix}-{n}" for n in range(1, UNITS_PER_STATION + 1))
    return ids


def fleet_frame() -> pd.DataFrame:
    rows = []
    unit_share = 1.0 / (len(COMPRESSOR_STATIONS) * UNITS_PER_STATION)
    unit_ids = iter(compressor_unit_ids())
    for site in COMPRESSOR_STATIONS:
        for n in range(UNITS_PER_STATION):
            # Units of one station stand a few hundred metres apart.
            rows.append(_row(next(unit_ids), site, unit_share, dx=0.3 * n))
    for asset_id, site in PEAKING_SITES.items():
        rows.append(_row(asset_id, site, PEAKING_SHARES[asset_id]))
    rows.append(_row("STOR-1", STORAGE_SITE, 1.0))
    return pd.DataFrame(rows)


def _row(asset_id: str, site: Site, share: float, dx: float = 0.0) -> dict:
    x, y = site.x_km + dx, site.y_km
    return {
        "asset_id": asset_id,
        "kind": site.kind,
        "station": site.station,
        "resource": site.resource,
        "capacity_share": share,
        "x_km": x,
        "y_km": y,
        "elevation_m": round(float(elevation_m(x, y)), 3),
    }


def generate(settings: Settings) -> list[Path]:
    out = settings.synthetic_dir / "world" / "assets.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    fleet_frame().to_csv(out, index=False)
    return [out]
