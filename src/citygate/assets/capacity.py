"""How much of each supply resource is available in each month of the plan year.

Each asset loses days of service to the rules below. The days an asset is down in a month, as a
share of the month, are its ``lost_fraction``. A resource's availability in a month is
``1 - sum(capacity_share * lost_fraction)`` over the assets that provide it, never below zero.

Rules
-----
=============== ======================================================== ==================================
reason          trigger                                                  outage
=============== ======================================================== ==================================
flood           water depth at the site of at least 1.0 m                45 days from the start of the storm month
flood           water depth at the site of at least 0.3 m                20 days from the start of the storm month
inspection:<c>  a finding of defect class <c> with confidence >= 0.5     REPAIR_DAYS[<c>] days from plan start
reinspection    a finding with confidence below 0.5                      2 days from plan start
overhaul        predicted end of life falls inside the plan year, and    21 days, starting 14 days before the end
                the prediction is below the healthy band (see below)
anomaly_alert   the anomaly detector alerts                              3 days from plan start
=============== ======================================================== ==================================

Assumptions
-----------
- One operating cycle is one day, so a predicted RUL of N cycles ends N days after the health ``as_of`` date.
- An asset with several findings is repaired by parallel crews, so it is down for the longest of them.
- Days are charged to one reason only, in the order of the table (flood first), so an asset down for two
  reasons on the same day is not counted twice and the detail rows add up to the asset's loss.
- An overhaul is planned only when the predicted end of life falls inside the plan year, even when the
  planned start would.
- The RUL model is trained on targets capped at RUL_CAP cycles (the usual C-MAPSS treatment: wear cannot
  be dated while a turbine is still healthy). A prediction within 10 percent of the cap therefore means
  "no datable wear yet", not "fails on day RUL_CAP", and such a unit gets no overhaul from this rule.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from citygate.assets.preprocess import RUL_CAP
from citygate.core.contracts import RESOURCES, AssetHealth, Capacity, FloodImpact, InspectionFindings

OVERHAUL_DAYS = 21
OVERHAUL_LEAD_DAYS = 14
# Predictions at or above this many cycles sit in the model's healthy band and schedule no overhaul.
HEALTHY_BAND_CYCLES = 0.9 * RUL_CAP
ANOMALY_ALERT_DAYS = 3
REINSPECTION_DAYS = 2
MIN_FINDING_CONFIDENCE = 0.5
REPAIR_DAYS = {"clean": 0, "coating_loss": 3, "pitting": 7, "corrosion": 14, "hotspot": 10, "crack": 30}
# (minimum depth in metres, days out), deepest first: the first row a site's depth reaches applies.
FLOOD_OUTAGE_DAYS = ((1.0, 45), (0.3, 20))

REASON_FLOOD = "flood"
REASON_REINSPECTION = "reinspection"
REASON_OVERHAUL = "overhaul"
REASON_ANOMALY_ALERT = "anomaly_alert"
REASON_INSPECTION_PREFIX = "inspection:"


@dataclass(frozen=True)
class Outage:
    """An asset is down for ``days`` days from the day numbered ``start_day`` (0 is the first day of the plan)."""

    reason: str
    start_day: int
    days: int


def build_capacity(
    assets: pd.DataFrame,
    months: tuple[date, ...],
    health: AssetHealth,
    findings: InspectionFindings,
    flood: FloodImpact,
) -> Capacity:
    """Apply every rule to every asset in ``assets`` (``asset_id, resource, capacity_share``)."""
    _require_known_assets(assets, health.frame, findings.frame, flood.frame)
    calendar = _Calendar(months)
    repair_outages = _inspection_outages(findings.frame)
    overhaul_outages = _overhaul_outages(health, calendar)
    alerted = set(health.frame.loc[health.frame["is_alert"].astype(bool), "asset_id"])
    flood_outages = _flood_outages(flood, calendar)

    rows = []
    for asset in assets.itertuples():
        outages = [
            *flood_outages.get(asset.asset_id, []),
            *repair_outages.get(asset.asset_id, []),
            *overhaul_outages.get(asset.asset_id, []),
            *([Outage(REASON_ANOMALY_ALERT, 0, ANOMALY_ALERT_DAYS)] if asset.asset_id in alerted else []),
        ]
        for reason, month, lost in _lost_fractions(outages, calendar):
            rows.append((asset.asset_id, asset.resource, months[month], lost, reason))
    detail = pd.DataFrame(rows, columns=list(Capacity.DETAIL_COLUMNS))

    available = {resource: np.ones(len(months)) for resource in RESOURCES}
    shares = assets.set_index("asset_id")["capacity_share"]
    for row in detail.itertuples():
        available[row.resource][months.index(row.month)] -= shares[row.asset_id] * row.lost_fraction
    return Capacity(
        months=months, detail=detail, **{r: np.clip(available[r], 0.0, 1.0) for r in RESOURCES}
    )


def _require_known_assets(assets: pd.DataFrame, *inputs: pd.DataFrame) -> None:
    known = set(assets["asset_id"])
    unknown = sorted({a for frame in inputs for a in frame["asset_id"]} - known)
    if unknown:
        raise ValueError(f"capacity inputs refer to assets that are not in dim_asset: {unknown}")


class _Calendar:
    """The days of the plan year, numbered from 0 at the first day of the first month."""

    def __init__(self, months: tuple[date, ...]):
        self.start = months[0]
        month_starts = [*months, _next_month(months[-1])]
        self.month_bounds = [(m - self.start).days for m in month_starts]
        self.n_days = self.month_bounds[-1]

    def day_of(self, when: date) -> int:
        return (when - self.start).days

    def days_in_month(self, month: int) -> int:
        return self.month_bounds[month + 1] - self.month_bounds[month]


def _next_month(first_of_month: date) -> date:
    return date(first_of_month.year + first_of_month.month // 12, first_of_month.month % 12 + 1, 1)


def _lost_fractions(outages: list[Outage], calendar: _Calendar) -> Iterator[tuple[str, int, float]]:
    """``(reason, month, share of the month)`` for each reason that takes the asset down in a month."""
    reason_of_day: list[str | None] = [None] * calendar.n_days
    for outage in outages:  # earlier outages in the list win a day they share with a later one
        for day in range(max(outage.start_day, 0), min(outage.start_day + outage.days, calendar.n_days)):
            if reason_of_day[day] is None:
                reason_of_day[day] = outage.reason
    for month in range(len(calendar.month_bounds) - 1):
        first, last = calendar.month_bounds[month], calendar.month_bounds[month + 1]
        days_down: dict[str, int] = {}
        for reason in reason_of_day[first:last]:
            if reason is not None:
                days_down[reason] = days_down.get(reason, 0) + 1
        for reason, count in days_down.items():
            yield reason, month, count / calendar.days_in_month(month)


def _inspection_outages(findings: pd.DataFrame) -> dict[str, list[Outage]]:
    """The longest repair (or reinspection) among an asset's findings, from the start of the plan year."""
    outages: dict[str, list[Outage]] = {}
    for asset_id, photos in findings.groupby("asset_id"):
        candidates = [_finding_outage(photo.predicted_class, photo.confidence) for photo in photos.itertuples()]
        longest = max(candidates, key=lambda outage: outage.days)
        if longest.days > 0:
            outages[asset_id] = [longest]
    return outages


def _finding_outage(predicted_class: str, confidence: float) -> Outage:
    if confidence < MIN_FINDING_CONFIDENCE:
        return Outage(REASON_REINSPECTION, 0, REINSPECTION_DAYS)
    return Outage(REASON_INSPECTION_PREFIX + predicted_class, 0, REPAIR_DAYS[predicted_class])


def _overhaul_outages(health: AssetHealth, calendar: _Calendar) -> dict[str, list[Outage]]:
    outages: dict[str, list[Outage]] = {}
    for unit in health.frame.itertuples():
        if unit.predicted_rul_cycles >= HEALTHY_BAND_CYCLES:
            continue
        # A turbine predicted to be at its end of life already is overhauled from the first day.
        end_of_life = calendar.day_of(health.as_of) + max(round(unit.predicted_rul_cycles), 1)
        if 0 <= end_of_life < calendar.n_days:
            outages[unit.asset_id] = [Outage(REASON_OVERHAUL, end_of_life - OVERHAUL_LEAD_DAYS, OVERHAUL_DAYS)]
    return outages


def _flood_outages(flood: FloodImpact, calendar: _Calendar) -> dict[str, list[Outage]]:
    if flood.storm_month is None:
        return {}
    storm_day = calendar.day_of(flood.storm_month)
    outages: dict[str, list[Outage]] = {}
    for site in flood.frame.itertuples():
        for minimum_depth, days in FLOOD_OUTAGE_DAYS:
            if site.max_depth_m >= minimum_depth:
                outages[site.asset_id] = [Outage(REASON_FLOOD, storm_day, days)]
                break
    return outages

