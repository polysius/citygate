"""How much of each supply resource is available in each month of the plan year.

Each asset loses days of service to the rules below. The days an asset is down in a month, as a
share of the month, are its ``lost_fraction``. A resource's availability in a month is
``1 - sum(capacity_share * lost_fraction)`` over the assets that provide it, never below zero.
An overhaul that still has slack is not counted here: it becomes a maintenance job, and the supply
plan chooses its month.

Rules
-----
=============== ======================================================== ==================================
reason          trigger                                                  outage
=============== ======================================================== ==================================
flood           water depth at the site of at least 0.3 m                FLOOD_DEPTH_DAMAGE days, from the start
                                                                         of the storm month
inspection:<c>  a finding of defect class <c> with confidence >= 0.5     REPAIR_DAYS[<c>] days from plan start
reinspection    a finding with confidence below 0.5                      2 days from plan start
overhaul        predicted end of life falls inside the plan year         a 21 day maintenance job that must be
                                                                         under way 14 days before the end
                                                                         (see Overhauls)
anomaly_alert   the anomaly detector alerts                              3 days from plan start
=============== ======================================================== ==================================

Overhauls
---------
The planner's usual rule starts an overhaul OVERHAUL_LEAD_DAYS (14) days before the predicted end of life.
That is also the latest safe start, so a job's window runs from the first plan month to the month of that
date: the supply plan can bring an overhaul forward but never push it past the usual margin. A unit with no
slack left (the usual date is the first day of the plan, or earlier) keeps a fixed 21 day outage from day 0.

Assumptions
-----------
- One operating cycle is DAYS_PER_CYCLE (four) days (see data.py), so a predicted RUL of N cycles ends 4N days
  after the health ``as_of`` date.
- An asset with several findings is repaired by parallel crews, so it is down for the longest of them.
- Days are charged to one reason only, in the order of the table (flood first), so an asset down for two
  reasons on the same day is not counted twice and the detail rows add up to the asset's loss.
- An overhaul is planned only when the predicted end of life falls inside the plan year, even when the
  usual start would.
- The RUL model is trained on targets capped at RUL_CAP cycles (the usual C-MAPSS treatment: wear cannot
  be dated while a turbine is still healthy). A prediction near the cap therefore means "no datable wear yet".
  The cap is 500 days, past the end of the plan year, so such a unit gets no overhaul.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Iterator, Set
from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from citygate.assets.data import DAYS_PER_CYCLE
from citygate.core.contracts import (
    EVERY_SITE,
    RESOURCES,
    AssetHealth,
    Capacity,
    FloodImpact,
    InspectionFindings,
    SiteProtection,
    SurgeCapacity,
)

OVERHAUL_DAYS = 21
OVERHAUL_LEAD_DAYS = 14
ANOMALY_ALERT_DAYS = 3
REINSPECTION_DAYS = 2
MIN_FINDING_CONFIDENCE = 0.5
REPAIR_DAYS = {"clean": 0, "coating_loss": 3, "pitting": 7, "corrosion": 14, "hotspot": 10, "crack": 30}
# ASSUMPTION: a depth-damage curve for a supply plant, (depth in metres, days out), read by linear
# interpolation. Below the first depth the plant keeps running; past the last, restoration time levels off.
# Deeper water floods more equipment and takes longer to restore, so a 3 m surge must cost more than a
# 2 m one; a step rule made every surge past a metre look alike.
FLOOD_DEPTH_DAMAGE = ((0.3, 20), (1.0, 45), (2.0, 90), (3.0, 120))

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
    """Apply every rule to every asset in ``assets`` (``asset_id, resource, capacity_share``).

    The result holds the certain derates, a what-if storm among them. It also carries the capacity under
    each of the flood's surge states and with no storm at all, and the capacity there would be with each
    flooded site protected.
    """
    _require_known_assets(assets, health.frame, findings.frame, flood.frame, *(s.frame for s in flood.surge_states))
    calendar = _Calendar(months)
    repair_outages = _inspection_outages(findings.frame)
    overhaul_starts = usual_overhaul_starts(health, months)
    overdue_overhauls = _fixed_overhaul_outages(overhaul_starts)
    alerted = set(health.frame.loc[health.frame["is_alert"].astype(bool), "asset_id"])

    def capacity_with(flood_outages: dict[str, list[Outage]]) -> Capacity:
        detail = _derates(assets, calendar, months, [flood_outages, repair_outages, overdue_overhauls], alerted)
        available = _available(assets, detail, months)
        maintenance = _maintenance_jobs(assets, overhaul_starts, calendar)
        return Capacity(months=months, detail=detail, maintenance=maintenance, **available)

    certain_outages = _flood_outages(flood.frame, flood.storm_month, calendar)
    state_outages = [_flood_outages(state.frame, flood.risk_month, calendar) for state in flood.surge_states]

    def capacity_protecting(protected: Set[str]) -> Capacity:
        """The capacity, certain and under each surge state, when the ``protected`` sites cannot flood."""
        certain = capacity_with(_without_sites(certain_outages, protected))
        if not flood.surge_states:
            return certain
        surge_states = tuple(
            SurgeCapacity(state.surge_m, state.probability, capacity_with(_without_sites(outages, protected)))
            for state, outages in zip(flood.surge_states, state_outages, strict=True)
        )
        return replace(
            certain, surge_states=surge_states, risk_month=flood.risk_month, without_flood=capacity_with({})
        )

    base = capacity_protecting(frozenset())
    if not flood.surge_states:
        return base
    flooded = {
        asset_id
        for state, outages in zip(flood.surge_states, state_outages, strict=True) if state.probability > 0
        for asset_id in outages
    }
    return replace(base, protections=_protections(assets, flooded, capacity_protecting))


def _without_sites(outages: dict[str, list[Outage]], protected: Set[str]) -> dict[str, list[Outage]]:
    return {asset_id: found for asset_id, found in outages.items() if asset_id not in protected}


def _protections(
    assets: pd.DataFrame, flooded: Set[str], capacity_protecting: Callable[[Set[str]], Capacity]
) -> tuple[SiteProtection, ...]:
    """One what-if for each flooded site, then one that protects every site."""
    one_site = [
        SiteProtection(asset.asset_id, asset.resource, capacity_protecting({asset.asset_id}))
        for asset in assets.itertuples() if asset.asset_id in flooded
    ]
    every_site = SiteProtection(EVERY_SITE, None, capacity_protecting(set(assets["asset_id"])))
    return (*one_site, every_site)


def _derates(
    assets: pd.DataFrame,
    calendar: _Calendar,
    months: tuple[date, ...],
    outages_by_rule: list[dict[str, list[Outage]]],
    alerted: set[str],
) -> pd.DataFrame:
    """One row per asset, month and reason it is down. Earlier rules win a day they share with later ones."""
    rows = []
    for asset in assets.itertuples():
        outages = [
            *(outage for rule in outages_by_rule for outage in rule.get(asset.asset_id, [])),
            *([Outage(REASON_ANOMALY_ALERT, 0, ANOMALY_ALERT_DAYS)] if asset.asset_id in alerted else []),
        ]
        for reason, month, lost in _lost_fractions(outages, calendar):
            rows.append((asset.asset_id, asset.resource, months[month], lost, reason))
    return pd.DataFrame(rows, columns=list(Capacity.DETAIL_COLUMNS))


def _available(assets: pd.DataFrame, detail: pd.DataFrame, months: tuple[date, ...]) -> dict[str, np.ndarray]:
    """Each resource's share still available in each month, never below zero."""
    available = {resource: np.ones(len(months)) for resource in RESOURCES}
    shares = assets.set_index("asset_id")["capacity_share"]
    for row in detail.itertuples():
        available[row.resource][months.index(row.month)] -= shares[row.asset_id] * row.lost_fraction
    return {r: np.clip(available[r], 0.0, 1.0) for r in RESOURCES}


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

    def month_of(self, day: int) -> int:
        """The index of the plan month that holds ``day``, which must be a day of the plan year."""
        return bisect_right(self.month_bounds, day) - 1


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


def end_of_life_days(health: AssetHealth, months: tuple[date, ...]) -> dict[str, int]:
    """The day of the plan year on which each unit's life ends, for the units that end inside the year."""
    calendar = _Calendar(months)
    days: dict[str, int] = {}
    for unit in health.frame.itertuples():
        # A turbine at its end of life already counts as failing on the first day.
        days_left = max(round(unit.predicted_rul_cycles * DAYS_PER_CYCLE), 1)
        end_of_life = calendar.day_of(health.as_of) + days_left
        if 0 <= end_of_life < calendar.n_days:
            days[unit.asset_id] = end_of_life
    return days


def usual_overhaul_starts(health: AssetHealth, months: tuple[date, ...]) -> dict[str, int]:
    """The day the planner's rule starts each overhaul, for the units predicted to fail inside the plan year."""
    return {
        asset_id: max(end_of_life - OVERHAUL_LEAD_DAYS, 0)  # overdue work starts at once
        for asset_id, end_of_life in end_of_life_days(health, months).items()
    }


def _fixed_overhaul_outages(starts: dict[str, int]) -> dict[str, list[Outage]]:
    """The overhauls with no slack left, which are under way from the first day."""
    return {
        asset_id: [Outage(REASON_OVERHAUL, 0, OVERHAUL_DAYS)] for asset_id, start in starts.items() if start == 0
    }


def _maintenance_jobs(assets: pd.DataFrame, starts: dict[str, int], calendar: _Calendar) -> pd.DataFrame:
    """The overhauls that can still be moved: any month up to the one the usual start falls in."""
    rows = []
    for asset in assets.itertuples():
        start = starts.get(asset.asset_id, 0)
        if start > 0:
            rows.append((
                asset.asset_id, asset.resource, asset.capacity_share, OVERHAUL_DAYS,
                0, calendar.month_of(start), start,
            ))
    return pd.DataFrame(rows, columns=list(Capacity.MAINTENANCE_COLUMNS))


def _flood_outages(depths: pd.DataFrame, storm_month: date | None, calendar: _Calendar) -> dict[str, list[Outage]]:
    """The outage each flooded site suffers from the start of ``storm_month``; none without a storm month."""
    if storm_month is None:
        return {}
    storm_day = calendar.day_of(storm_month)
    outages: dict[str, list[Outage]] = {}
    for site in depths.itertuples():
        days = flood_outage_days(site.max_depth_m)
        if days:
            outages[site.asset_id] = [Outage(REASON_FLOOD, storm_day, days)]
    return outages


def flood_outage_days(depth_m: float) -> int:
    """Days a site stays out after a flood ``depth_m`` deep, from the depth-damage curve."""
    depths, days = zip(*FLOOD_DEPTH_DAMAGE, strict=True)
    if depth_m < depths[0]:
        return 0
    return round(float(np.interp(depth_m, depths, days)))

