"""Gold: the tables every module reads, built from silver, plus the marts the text-to-SQL agent queries.

Ported in spirit from lakehouse-pipeline's dbt star schema: facts and dimensions that are a typed,
column-for-column view of silver, with a ``source`` column saying whether each row is real, derived
or synthetic. Each gold table declares which sources it needs, so the build can leave a table
alone when one of them is quarantined.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from citygate.core.catalog import GOLD_BY_NAME, GOLD_TABLES, SOURCES_BY_NAME, Provenance
from citygate.core.warehouse import Warehouse
from citygate.lakehouse.bronze import sha256_of
from citygate.lakehouse.silver import silver_table
from citygate.world.sendout import HDD_BASE_F, disaggregate

Builder = Callable[[Warehouse, Path], None]


@dataclass(frozen=True)
class GoldSpec:
    table: str
    inputs: tuple[str, ...]  # source names; the table is rebuilt only when all of them are healthy
    build: Builder


def _quoted(columns: tuple[str, ...]) -> str:
    return ", ".join(f'"{c}"' for c in columns)


def _from_silver(source: str, table: str, select: str | None = None) -> GoldSpec:
    """Gold that is the source's silver rows in catalog order, with its provenance appended."""
    provenance = SOURCES_BY_NAME[source].provenance.value
    default_select = _quoted(GOLD_BY_NAME[table].columns[:-1])

    def build(warehouse: Warehouse, data_dir: Path) -> None:
        warehouse.execute(
            f'CREATE OR REPLACE TABLE "{table}" AS'
            f" SELECT {select or default_select}, '{provenance}' AS source FROM {silver_table(source)}"
        )

    return GoldSpec(table, (source,), build)


def _weather_select() -> str:
    mean = '("tmax_f" + "tmin_f") / 2.0'
    return f'"date", "tmax_f", "tmin_f", {mean} AS tavg_f, greatest({HDD_BASE_F} - {mean}, 0.0) AS hdd65'


def _build_sendout(warehouse: Warehouse, data_dir: Path) -> None:
    """Spread each real monthly total over its days. The rule lives in citygate.world.sendout."""
    weather = warehouse.query(f"SELECT date, tmax_f, tmin_f FROM {silver_table('weather_daily')}")
    gas = warehouse.query(f"SELECT * FROM {silver_table('gas_monthly')}")
    sendout = disaggregate(gas, weather)
    sendout["date"] = sendout["date"].dt.date
    warehouse.replace("fct_sendout_daily", sendout.assign(source=Provenance.DERIVED.value))


def _build_documents(warehouse: Warehouse, data_dir: Path) -> None:
    """The filed documents, each with the sha256 of its file so a later edit is visible."""
    documents = warehouse.query(f"SELECT * FROM {silver_table('documents')}")
    documents["sha256"] = [sha256_of(data_dir / path) for path in documents["path"]]
    documents["source"] = SOURCES_BY_NAME["documents"].provenance.value
    warehouse.replace("dim_document", documents[list(GOLD_BY_NAME["dim_document"].columns)])


GOLD_SPECS: tuple[GoldSpec, ...] = (
    _from_silver("weather_daily", "fct_weather_daily", select=_weather_select()),
    _from_silver("gas_monthly", "fct_gas_monthly"),
    GoldSpec("fct_sendout_daily", ("weather_daily", "gas_monthly"), _build_sendout),
    _from_silver("customer_counts", "dim_customer_counts"),
    _from_silver("assets", "dim_asset"),
    _from_silver("sensor_readings", "fct_sensor_readings"),
    _from_silver("sensor_truth", "eval_sensor_truth"),
    _from_silver("customers", "dim_customer"),
    _from_silver("offers", "dim_offer"),
    _from_silver("interactions", "fct_interactions"),
    _from_silver("inspections", "fct_inspections"),
    _from_silver("defect_library", "dim_defect_library"),
    _from_silver("inspection_truth", "eval_inspection_truth"),
    GoldSpec("dim_document", ("documents",), _build_documents),
)

_covered = {spec.table for spec in GOLD_SPECS}
if _covered != {t.name for t in GOLD_TABLES}:
    raise ValueError(f"gold tables without a build: {sorted({t.name for t in GOLD_TABLES} - _covered)}")


def build_gold_table(warehouse: Warehouse, spec: GoldSpec, data_dir: Path) -> None:
    """Build one gold table and check it has exactly the columns the catalog promises."""
    spec.build(warehouse, data_dir)
    built = tuple(warehouse.query(f'SELECT * FROM "{spec.table}" LIMIT 0').columns)
    expected = GOLD_BY_NAME[spec.table].columns
    if built != expected:
        raise ValueError(f"{spec.table} has columns {built}, the catalog says {expected}")


# --- Marts for the text-to-SQL agent -------------------------------------------------------------


class Mart(NamedTuple):
    name: str
    columns: tuple[str, ...]
    description: str


MARTS: list[Mart] = [
    Mart(
        "metric_monthly_sendout", ("month", "sector", "mmcf", "hdd65", "source"),
        "Monthly send-out in MMcf by sector with the month's heating degree days (65F base). month is"
        " the first day. The send-out is derived from published monthly deliveries.",
    ),
    Mart(
        "metric_offer_funnel", ("offer_id", "category", "views", "clicks", "enrolls", "enroll_rate"),
        "Per efficiency offer, how many view, click and enrol events it had. enrolls counts every enrolment,"
        " including customers who enrolled without being shown the offer. enroll_rate counts only the"
        " enrolments of customers who viewed the offer, divided by views, null for an offer nobody viewed.",
    ),
    Mart(
        "metric_customer_segments", ("segment", "heating_system", "customers", "avg_annual_therms"),
        "Sampled customers and their average annual therms, by segment and heating system.",
    ),
]


@dataclass(frozen=True)
class MartSpec:
    name: str
    inputs: tuple[str, ...]  # gold tables
    sql: str


MART_SPECS: tuple[MartSpec, ...] = (
    MartSpec(
        "metric_monthly_sendout", ("fct_sendout_daily", "fct_weather_daily"),
        """
        SELECT s.month, s.sector, s.mmcf, w.hdd65, 'derived' AS source
        FROM (
            SELECT date_trunc('month', "date")::DATE AS month, sector, sum(mmcf) AS mmcf
            FROM fct_sendout_daily GROUP BY ALL
        ) s
        JOIN (
            SELECT date_trunc('month', "date")::DATE AS month, sum(hdd65) AS hdd65
            FROM fct_weather_daily GROUP BY ALL
        ) w USING (month)
        ORDER BY s.month, s.sector
        """,
    ),
    MartSpec(
        "metric_offer_funnel", ("dim_offer", "fct_interactions"),
        """
        SELECT offer_id, category, views, clicks, enrolls, enrolls_after_view::DOUBLE / NULLIF(views, 0) AS enroll_rate
        FROM (
            SELECT o.offer_id, o.category,
                   count(*) FILTER (WHERE i.event = 'view') AS views,
                   count(*) FILTER (WHERE i.event = 'click') AS clicks,
                   count(*) FILTER (WHERE i.event = 'enroll') AS enrolls,
                   count(*) FILTER (WHERE i.event = 'enroll' AND i.viewed) AS enrolls_after_view
            FROM dim_offer o
            LEFT JOIN (
                -- Customers kept out of offers still enrol on their own; a funnel rate counts only the shown.
                SELECT *, bool_or(event = 'view') OVER (PARTITION BY customer_id, offer_id) AS viewed
                FROM fct_interactions
            ) i USING (offer_id)
            GROUP BY o.offer_id, o.category
        )
        ORDER BY offer_id
        """,
    ),
    MartSpec(
        "metric_customer_segments", ("dim_customer",),
        """
        SELECT segment, heating_system, count(*) AS customers, avg(annual_therms) AS avg_annual_therms
        FROM dim_customer GROUP BY segment, heating_system ORDER BY segment, heating_system
        """,
    ),
)

if [m.name for m in MARTS] != [m.name for m in MART_SPECS]:
    raise ValueError("MARTS and MART_SPECS must list the same marts in the same order")


def build_mart(warehouse: Warehouse, spec: MartSpec) -> None:
    warehouse.execute(f'CREATE OR REPLACE TABLE "{spec.name}" AS {spec.sql}')
    built = tuple(warehouse.query(f'SELECT * FROM "{spec.name}" LIMIT 0').columns)
    expected = next(m.columns for m in MARTS if m.name == spec.name)
    if built != expected:
        raise ValueError(f"{spec.name} has columns {built}, MARTS says {expected}")
