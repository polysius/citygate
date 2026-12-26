"""The choices the supply plan has for each turbine overhaul, priced in pipeline capacity.

assets.capacity says which turbines need an overhaul, how long it takes and the months it may be done in.
A job can be done inside any one month of that window, or on the planner's usual date, which may run over
into the next month. Each choice is the pipeline capacity it takes away in each plan month.

Assumptions
-----------
- An overhaul is work of its own: its days add to the unit's other outages in the month, up to the whole
  month. A unit that is down for all of a month anyway loses nothing more to an overhaul done then.
- Only pipeline equipment is overhauled.
- Crews are not limited: any number of units can be overhauled in the same month.
"""

from bisect import bisect_right
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from itertools import accumulate

import numpy as np
import pandas as pd

from citygate.core.contracts import Capacity, SupplyPlan

SCHEDULABLE_RESOURCE = "pipeline"


@dataclass(frozen=True, eq=False)
class Overhaul:
    """One way of doing a job: the month it starts in and the pipeline capacity it takes in each month."""

    asset_id: str
    start_month: int
    lost_mmcf: np.ndarray


@dataclass(frozen=True, eq=False)
class OverhaulJob:
    """One turbine's overhaul and the ways the plan may do it."""

    asset_id: str
    usual: Overhaul  # on the date the planner's rule picks
    choices: tuple[Overhaul, ...]  # the optimiser takes exactly one


class _PlanDays:
    """The days of each plan month, counted from 0 at the first day of the plan year."""

    def __init__(self, months: tuple[date, ...]):
        lengths = [monthrange(m.year, m.month)[1] for m in months]
        self.lengths = np.array(lengths)
        self.starts = np.array(list(accumulate(lengths[:-1], initial=0)))

    def month_of(self, day: int) -> int:
        return bisect_right(self.starts, day) - 1

    def inside_one_month(self, month: int, duration: int) -> np.ndarray:
        """Days of work per month when a job of ``duration`` days is done within ``month``."""
        days = np.zeros(len(self.lengths))
        days[month] = duration
        return days

    def from_day(self, first_day: int, duration: int) -> np.ndarray:
        """Days of work per month when a job runs for ``duration`` days from ``first_day``."""
        end_of_work = np.minimum(self.starts + self.lengths, first_day + duration)
        return np.maximum(end_of_work - np.maximum(self.starts, first_day), 0)


def overhaul_jobs(capacity: Capacity, contracted_pipeline_mmcf: float) -> tuple[OverhaulJob, ...]:
    """The jobs of ``capacity.maintenance`` with every choice priced, in the order of its rows."""
    unschedulable = sorted(set(capacity.maintenance["resource"]) - {SCHEDULABLE_RESOURCE})
    if unschedulable:
        raise ValueError(f"Only pipeline maintenance can be scheduled, found jobs on {unschedulable}")
    plan_days = _PlanDays(capacity.months)
    return tuple(
        _overhaul_job(job, capacity, plan_days, contracted_pipeline_mmcf)
        for job in capacity.maintenance.itertuples()
    )


def _overhaul_job(job, capacity: Capacity, plan_days: _PlanDays, contracted_pipeline_mmcf: float) -> OverhaulJob:
    still_up = 1 - _down_share_by_month(capacity, job.asset_id)

    def overhaul(start_month: int, work_days: np.ndarray) -> Overhaul:
        down_share = np.minimum(work_days / plan_days.lengths, still_up)
        return Overhaul(job.asset_id, start_month, contracted_pipeline_mmcf * job.share * down_share)

    usual_month = plan_days.month_of(job.rule_start_day)
    usual = overhaul(usual_month, plan_days.from_day(job.rule_start_day, job.duration_days))
    choices = [
        overhaul(month, plan_days.inside_one_month(month, job.duration_days))
        for month in range(job.earliest_month, job.latest_month + 1)
    ]
    if job.earliest_month <= usual_month <= job.latest_month:
        choices.append(usual)
    return OverhaulJob(job.asset_id, usual, tuple(choices))


def _down_share_by_month(capacity: Capacity, asset_id: str) -> np.ndarray:
    """The share of each plan month the asset is already down for other reasons."""
    rows = capacity.detail[capacity.detail["asset_id"] == asset_id]
    down = rows.groupby("month")["lost_fraction"].sum()
    return np.clip([down.get(month, 0.0) for month in capacity.months], 0.0, 1.0)


def maintenance_schedule(
    capacity: Capacity, jobs: tuple[OverhaulJob, ...], chosen: tuple[Overhaul, ...]
) -> pd.DataFrame:
    """Each job's chosen month beside its window and usual month, for the SupplyPlan."""
    months = capacity.months
    rows = [
        (
            job.asset_id, months[job.earliest_month], months[job.latest_month],
            months[planned.usual.start_month], months[overhaul.start_month], job.share,
        )
        for job, planned, overhaul in zip(capacity.maintenance.itertuples(), jobs, chosen, strict=True)
    ]
    return pd.DataFrame(rows, columns=list(SupplyPlan.MAINTENANCE_COLUMNS))
