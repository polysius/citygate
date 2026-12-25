"""Silver layer rules kept as plain data, so they can be read and tested without a warehouse.

Ported from lakehouse-pipeline's silver/rules.py: typed columns, reject rules that each carry a
reason, and code-to-label maps. One ``SourceRules`` per catalog source. A row is rejected with the
first reason that applies: a required column that is empty or not of its type, then the source's own
rules in order, then a repeated key. Only rows that pass the other rules compete for a key, and the
first of them wins.

Conditions are DuckDB SQL over the typed silver column names and are true when the row is bad.
"""

from __future__ import annotations

from dataclasses import dataclass

from citygate.core.catalog import SOURCES, SOURCES_BY_NAME
from citygate.core.contracts import DEFECT_CLASSES, RESOURCES
from citygate.lakehouse.thresholds import MAX_REJECT_RATE, Frequency

# Short type names used in the rules tables, and the DuckDB type each stands for.
SQL_TYPES = {
    "text": "VARCHAR",
    "int": "BIGINT",
    "double": "DOUBLE",
    "date": "DATE",
    "timestamp": "TIMESTAMP",
}

# Code-to-label maps. Only the codes are checked; the labels are for readers of the rules.
FLEETS = {"history": "units that ran to failure", "current": "compressor units in service"}
EVENTS = {"view": "offer shown", "click": "offer opened", "enroll": "customer enrolled"}
DEFECT_LABELS = {
    "clean": "no defect", "crack": "crack", "corrosion": "corrosion", "pitting": "pitting",
    "coating_loss": "coating loss", "hotspot": "hotspot",
}

# Plausible Boston air temperatures in Fahrenheit. Wider than any record, tighter than a sensor fault.
TEMPERATURE_RANGE_F = (-60, 130)
YEAR_RANGE = (1900, 2100)


@dataclass(frozen=True)
class RejectRule:
    reason: str
    condition: str  # DuckDB condition that is true when the row is bad


@dataclass(frozen=True)
class SourceRules:
    source: str
    types: dict[str, str]  # column -> key of SQL_TYPES, in catalog order
    required: tuple[str, ...]
    key: tuple[str, ...] = ()  # columns that identify a row; a repeat of a valid row is rejected
    reject_rules: tuple[RejectRule, ...] = ()
    path_columns: tuple[str, ...] = ()  # columns whose file must exist under the data directory
    period_column: str | None = None  # the date or year column of a time series
    frequency: Frequency | None = None
    max_reject_rate: float = MAX_REJECT_RATE

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(self.types)

    @property
    def optional(self) -> tuple[str, ...]:
        return tuple(c for c in self.types if c not in self.required)


def _in_list(column: str, values: tuple[str, ...] | list[str]) -> str:
    quoted = ", ".join(f"'{v}'" for v in values)
    return f'"{column}" NOT IN ({quoted})'


def _outside(column: str, low: float, high: float) -> str:
    return f'("{column}" < {low} OR "{column}" > {high})'


def _negative(reason: str, *columns: str) -> RejectRule:
    return RejectRule(reason, " OR ".join(f'"{c}" < 0' for c in columns))


def _types(source: str, **overrides: str) -> dict[str, str]:
    """Every catalog column of ``source`` as text unless ``overrides`` gives a type."""
    columns = SOURCES_BY_NAME[source].columns
    unknown = set(overrides) - set(columns)
    if unknown:
        raise ValueError(f"{source} rules name columns the catalog lacks: {sorted(unknown)}")
    return {c: overrides.get(c, "text") for c in columns}


def _sensor_types() -> dict[str, str]:
    columns = SOURCES_BY_NAME["sensor_readings"].columns
    return {c: {"fleet": "text", "unit_id": "text", "cycle": "int"}.get(c, "double") for c in columns}


_RULES: tuple[SourceRules, ...] = (
    SourceRules(
        "weather_daily",
        _types("weather_daily", date="date", tmax_f="double", tmin_f="double"),
        required=("date", "tmax_f", "tmin_f"),
        key=("date",),
        reject_rules=(
            RejectRule("tmin_above_tmax", '"tmin_f" > "tmax_f"'),
            RejectRule(
                "temperature_out_of_range",
                f"{_outside('tmax_f', *TEMPERATURE_RANGE_F)} OR {_outside('tmin_f', *TEMPERATURE_RANGE_F)}",
            ),
        ),
        period_column="date", frequency=Frequency.DAILY,
    ),
    SourceRules(
        "gas_monthly",
        _types(
            "gas_monthly", month="date", residential_mmcf="double", commercial_mmcf="double",
            residential_price="double", commercial_price="double", citygate_price="double",
        ),
        # A month's citygate price is sometimes unpublished; every other column is always present.
        required=("month", "residential_mmcf", "commercial_mmcf", "residential_price", "commercial_price"),
        key=("month",),
        reject_rules=(
            RejectRule("month_not_first_of_month", 'day("month") <> 1'),
            _negative("negative_volume", "residential_mmcf", "commercial_mmcf"),
            _negative("negative_price", "residential_price", "commercial_price", "citygate_price"),
        ),
        period_column="month", frequency=Frequency.MONTHLY,
    ),
    SourceRules(
        "customer_counts",
        _types("customer_counts", year="int", residential_customers="double", commercial_customers="double"),
        required=("year", "residential_customers", "commercial_customers"),
        key=("year",),
        reject_rules=(
            RejectRule("year_out_of_range", _outside("year", *YEAR_RANGE)),
            _negative("negative_customers", "residential_customers", "commercial_customers"),
        ),
        period_column="year", frequency=Frequency.YEARLY,
    ),
    SourceRules(
        "assets",
        _types("assets", capacity_share="double", x_km="double", y_km="double", elevation_m="double"),
        required=("asset_id", "kind", "resource", "capacity_share", "x_km", "y_km"),
        key=("asset_id",),
        reject_rules=(
            RejectRule("unknown_resource", _in_list("resource", RESOURCES)),
            RejectRule("capacity_share_out_of_range", _outside("capacity_share", 0, 1)),
        ),
    ),
    SourceRules(
        "sensor_readings",
        _sensor_types(),
        required=tuple(SOURCES_BY_NAME["sensor_readings"].columns),
        key=("fleet", "unit_id", "cycle"),
        reject_rules=(
            RejectRule("unknown_fleet", _in_list("fleet", tuple(FLEETS))),
            RejectRule("non_positive_cycle", '"cycle" < 1'),
        ),
    ),
    SourceRules(
        "sensor_truth",
        _types("sensor_truth", true_rul_cycles="double"),
        required=("unit_id", "true_rul_cycles"),
        key=("unit_id",),
        reject_rules=(_negative("negative_rul", "true_rul_cycles"),),
    ),
    SourceRules(
        "customers",
        _types(
            "customers", home_age_years="double", floor_area_sqft="double", annual_therms="double",
            signup_date="date",
        ),
        required=("customer_id", "segment", "heating_system", "annual_therms", "signup_date"),
        key=("customer_id",),
        reject_rules=(
            _negative("negative_home_age", "home_age_years"),
            RejectRule("non_positive_floor_area", '"floor_area_sqft" <= 0'),
            _negative("negative_therms", "annual_therms"),
        ),
    ),
    SourceRules(
        "offers",
        _types(
            "offers", annual_therm_savings="double", upfront_cost_usd="double", rebate_usd="double",
            launched_on="date",
        ),
        required=("offer_id", "category", "title", "annual_therm_savings", "upfront_cost_usd", "rebate_usd"),
        key=("offer_id",),
        reject_rules=(_negative("negative_amount", "annual_therm_savings", "upfront_cost_usd", "rebate_usd"),),
    ),
    SourceRules(
        "interactions",
        _types("interactions", ts="timestamp"),
        required=("customer_id", "offer_id", "event", "ts"),
        reject_rules=(RejectRule("unknown_event", _in_list("event", tuple(EVENTS))),),
    ),
    SourceRules(
        "inspections",
        _types("inspections", taken_on="date"),
        required=("image_id", "asset_id", "taken_on", "path"),
        key=("image_id",),
        path_columns=("path",),
    ),
    SourceRules(
        "defect_library",
        _types("defect_library"),
        required=("image_id", "label", "path"),
        key=("image_id",),
        reject_rules=(RejectRule("unknown_defect_label", _in_list("label", DEFECT_CLASSES)),),
        path_columns=("path",),
    ),
    SourceRules(
        "inspection_truth",
        _types("inspection_truth"),
        required=("image_id", "true_class"),
        key=("image_id",),
        reject_rules=(RejectRule("unknown_defect_class", _in_list("true_class", DEFECT_CLASSES)),),
    ),
    SourceRules(
        "documents",
        _types("documents"),
        required=("doc_id", "title", "kind", "path"),
        key=("doc_id",),
        path_columns=("path",),
    ),
)

RULES: dict[str, SourceRules] = {r.source: r for r in _RULES}

# A source added to the catalog without rules would load untyped and ungated, so fail on import instead.
_missing = {s.name for s in SOURCES} - set(RULES)
if _missing:
    raise ValueError(f"catalog sources without lakehouse rules: {sorted(_missing)}")
