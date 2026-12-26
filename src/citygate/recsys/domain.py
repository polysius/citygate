"""What the synthetic utility knows about its customers and offers.

The generator draws attributes from these tables, and the ranker's attribute-match features read the
same tables, so a feature such as heating fit measures something the world really depends on.
"""

from __future__ import annotations

import zlib
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

# What each kind of event is worth. Views are exposure; clicks and enrolments are engagement.
EVENT_RATING = {"view": 1.0, "click": 2.0, "enroll": 3.0}
ENGAGED_RATING = EVENT_RATING["click"]
ENROLLED_RATING = EVENT_RATING["enroll"]

# The utility never shows offers to a random share of its customers, so that what the offers cause can be
# measured against what people do on their own. The list is a hash of the customer id, which has nothing
# to do with the customer's attributes.
HOLDOUT_ONE_IN = 5

RESIDENTIAL = "residential"
COMMERCIAL = "commercial"

RESIDENTIAL_HEATING = ("gas_boiler", "gas_furnace", "gas_plus_heat_pump", "gas_steam_boiler", "gas_space_heater")
COMMERCIAL_HEATING = ("gas_rooftop_unit", "gas_boiler", "gas_unit_heater")
HEATING_SYSTEMS = tuple(dict.fromkeys(RESIDENTIAL_HEATING + COMMERCIAL_HEATING))

INCOME_TIERS = ("low", "moderate", "middle", "high")
# What a household in each tier can put toward an upgrade without help, in dollars.
INCOME_BUDGET_USD = {"low": 800.0, "moderate": 2_000.0, "middle": 5_000.0, "high": 12_000.0}

# Annual therms per square foot by heating system, before the age adjustment.
THERMS_PER_SQFT = {
    "gas_boiler": 0.62,
    "gas_furnace": 0.55,
    "gas_plus_heat_pump": 0.32,
    "gas_steam_boiler": 0.72,
    "gas_space_heater": 0.80,
    "gas_rooftop_unit": 0.90,
    "gas_unit_heater": 1.00,
}

# Therms of gas one dollar of bill saving is worth, used to turn savings into a payback period.
PRICE_PER_THERM_USD = 1.6


@dataclass(frozen=True)
class CategorySpec:
    """One kind of offer: who it is for, what it saves and costs, and which heating systems it suits."""

    name: str
    label: str
    segment: str
    share_of_catalogue: float
    savings_therms: tuple[float, float]  # mean, standard deviation per year
    cost_usd: float
    rebate_share: tuple[float, float]  # low, high
    heating_fit: dict[str, float]  # missing heating systems fit at DEFAULT_FIT


DEFAULT_FIT = 0.15
_ANY_RESIDENTIAL = {h: 1.0 for h in RESIDENTIAL_HEATING}

CATEGORIES: tuple[CategorySpec, ...] = (
    CategorySpec("smart_thermostat", "Smart Thermostat Rebate", RESIDENTIAL, 0.09, (60, 15), 250, (0.4, 0.9),
                 {**_ANY_RESIDENTIAL, "gas_space_heater": 0.4}),
    CategorySpec("air_sealing", "Air Sealing Incentive", RESIDENTIAL, 0.10, (90, 25), 1_200, (0.5, 0.75),
                 _ANY_RESIDENTIAL),
    CategorySpec("attic_insulation", "Attic Insulation Incentive", RESIDENTIAL, 0.10, (140, 35), 3_000, (0.5, 0.75),
                 _ANY_RESIDENTIAL),
    CategorySpec("wall_insulation", "Wall Insulation Incentive", RESIDENTIAL, 0.08, (180, 40), 6_000, (0.4, 0.7),
                 _ANY_RESIDENTIAL),
    CategorySpec("heat_pump_rebate", "Heat Pump Rebate", RESIDENTIAL, 0.10, (420, 100), 14_000, (0.2, 0.45),
                 {"gas_boiler": 1.0, "gas_furnace": 1.0, "gas_steam_boiler": 0.8, "gas_space_heater": 0.6,
                  "gas_plus_heat_pump": 0.3}),
    CategorySpec("high_efficiency_furnace", "High-Efficiency Furnace Rebate", RESIDENTIAL, 0.10, (130, 30), 7_000,
                 (0.15, 0.35), {"gas_furnace": 1.0}),
    CategorySpec("boiler_tuneup", "Boiler Tune-Up Offer", RESIDENTIAL, 0.08, (45, 12), 250, (0.5, 1.0),
                 {"gas_boiler": 1.0, "gas_steam_boiler": 1.0}),
    CategorySpec("water_heater", "Efficient Water Heater Rebate", RESIDENTIAL, 0.10, (70, 20), 2_500, (0.15, 0.3),
                 _ANY_RESIDENTIAL),
    CategorySpec("home_energy_audit", "Home Energy Audit", RESIDENTIAL, 0.05, (40, 10), 150, (0.9, 1.0),
                 _ANY_RESIDENTIAL),
    CategorySpec("commercial_rtu", "Rooftop Unit Replacement", COMMERCIAL, 0.12, (900, 250), 25_000, (0.2, 0.4),
                 {"gas_rooftop_unit": 1.0, "gas_unit_heater": 0.4, "gas_boiler": 0.3}),
)
CATEGORY_BY_NAME = {c.name: c for c in CATEGORIES}
CATEGORY_NAMES = tuple(c.name for c in CATEGORIES)
COMMERCIAL_CATEGORIES = frozenset(c.name for c in CATEGORIES if c.segment == COMMERCIAL)


def heating_fit(category: str, heating_system: str) -> float:
    """How well an offer category suits a heating system, from 0.15 (barely) to 1 (made for it)."""
    return CATEGORY_BY_NAME[category].heating_fit.get(heating_system, DEFAULT_FIT)


def in_holdout(customer_ids: Iterable[str]) -> np.ndarray:
    """True for each customer the utility keeps out of all offers."""
    return np.array([zlib.crc32(str(customer).encode()) % HOLDOUT_ONE_IN == 0 for customer in customer_ids])


def offer_segment(category: str) -> str:
    return COMMERCIAL if category in COMMERCIAL_CATEGORIES else RESIDENTIAL
