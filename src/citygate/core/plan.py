"""The plan year every module works toward, read from the data rather than the clock.

The plan year starts the month after the last month of published deliveries, so the
supply plan always begins where the real data ends (September, the start of the gas
year forecast-to-decision plans). ``as_of`` is the day before it starts: the moment
the twin's asset health, recommendations and forecasts describe.
"""

from __future__ import annotations

from datetime import date, timedelta

from citygate.core.contracts import plan_months
from citygate.core.warehouse import Warehouse


def plan_start(warehouse: Warehouse) -> date:
    last = warehouse.query("SELECT max(month) AS last_month FROM fct_gas_monthly")["last_month"].iloc[0]
    last = date(last.year, last.month, 1)
    return date(last.year + last.month // 12, last.month % 12 + 1, 1)


def plan_year(warehouse: Warehouse) -> tuple[date, ...]:
    return plan_months(plan_start(warehouse))


def as_of(warehouse: Warehouse) -> date:
    return plan_start(warehouse) - timedelta(days=1)
