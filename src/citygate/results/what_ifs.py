"""Write the table under "What-if runs": what each run changed against the baseline."""

from __future__ import annotations

from collections.abc import Sequence

from citygate.core.contracts import RESOURCES
from citygate.report.fmt import joined
from citygate.results.fmt import markdown_table, month_name
from citygate.results.readings import (
    SHARE_TOLERANCE,
    VOLUME_TOLERANCE_MMCF,
    Tables,
    peaking_months,
    reference_figure,
    scenario_totals,
)


def what_moved(baseline: Tables, variant: Tables) -> list[str]:
    """In plain words, every way ``variant``'s inputs and decisions differ from the baseline's."""
    moved = [
        *_capacity_changes(baseline, variant),
        *_flooded_sites(variant),
        *_demand_changes(baseline, variant),
        *_peaking_changes(baseline, variant),
        *_nomination_changes(baseline, variant),
        *_overhaul_changes(baseline, variant),
    ]
    return moved or ["nothing in the plan moved"]


def _capacity_changes(baseline: Tables, variant: Tables) -> list[str]:
    before = baseline["art_capacity"].set_index("month")
    after = variant["art_capacity"].set_index("month")
    changes = []
    for resource in RESOURCES:
        months_by_change: dict[str, list[str]] = {}
        for month in before.index[(before[resource] - after[resource]).abs() > SHARE_TOLERANCE]:
            change = f"from {before.loc[month, resource]:.0%} to {after.loc[month, resource]:.0%}"
            months_by_change.setdefault(change, []).append(month_name(month))
        changes += [
            f"{resource} availability goes {change} in {joined(months)}" for change, months in months_by_change.items()
        ]
    return changes


def _flooded_sites(variant: Tables) -> list[str]:
    derates = variant["art_capacity_derates"]
    flooded = derates[derates["reason"] == "flood"].sort_values("month")
    return [
        f"flooding takes out {asset_id} in {joined([month_name(month) for month in rows['month']])}"
        for asset_id, rows in flooded.groupby("asset_id")
    ]


def _demand_changes(baseline: Tables, variant: Tables) -> list[str]:
    changes = []
    demand = scenario_totals(variant).mean() - scenario_totals(baseline).mean()
    if abs(demand) > VOLUME_TOLERANCE_MMCF:
        verb = "rises" if demand > 0 else "falls"
        changes.append(f"mean plan-year demand before programs {verb} by {abs(demand):,.0f} MMcf")
    before = baseline["art_demand_adjustment"]["reduction_mmcf"].sum()
    after = variant["art_demand_adjustment"]["reduction_mmcf"].sum()
    if abs(after - before) > VOLUME_TOLERANCE_MMCF:
        changes.append(f"the programs remove {after:,.0f} MMcf instead of {before:,.0f} MMcf")
    return changes


def _peaking_changes(baseline: Tables, variant: Tables) -> list[str]:
    before = peaking_months(baseline["art_supply_plan"])
    after = peaking_months(variant["art_supply_plan"])
    if before == after:
        return []
    return [f"peaking is contracted in {joined(after) or 'no month'} instead of {joined(before) or 'no month'}"]


def _nomination_changes(baseline: Tables, variant: Tables) -> list[str]:
    before = baseline["art_supply_plan"]["nomination_mmcf"].to_numpy()
    after = variant["art_supply_plan"]["nomination_mmcf"].to_numpy()
    if abs(after - before).max() <= VOLUME_TOLERANCE_MMCF:
        return []
    total = after.sum() - before.sum()
    if abs(total) <= VOLUME_TOLERANCE_MMCF:
        return ["pipeline nominations shift between months"]
    return [f"pipeline nominations {'rise' if total > 0 else 'fall'} by {abs(total):,.0f} MMcf"]


def _overhaul_changes(baseline: Tables, variant: Tables) -> list[str]:
    before_schedule = baseline["art_maintenance_schedule"].set_index("asset_id")
    after_schedule = variant["art_maintenance_schedule"].set_index("asset_id")
    before, after = before_schedule["chosen_month"], after_schedule["chosen_month"]
    changes = []
    for asset_id in sorted(set(before.index) | set(after.index)):
        if asset_id not in after.index:
            changes.append(f"the {asset_id} overhaul is no longer scheduled by the plan")
        elif asset_id not in before.index:
            changes.append(f"the plan now schedules the {asset_id} overhaul in {month_name(after[asset_id])}")
        elif month_name(before[asset_id]) != month_name(after[asset_id]):
            changes.append(
                f"the {asset_id} overhaul moves from {month_name(before[asset_id])} to {month_name(after[asset_id])}"
            )
        elif before_schedule.loc[asset_id, "kept_usual_date"] != after_schedule.loc[asset_id, "kept_usual_date"]:
            if after_schedule.loc[asset_id, "kept_usual_date"]:
                changes.append(f"the {asset_id} overhaul returns to its usual dates in {month_name(after[asset_id])}")
            else:
                changes.append(
                    f"the {asset_id} overhaul leaves its usual dates, staying in {month_name(after[asset_id])}"
                )
    return changes


def what_if_table(baseline: Tables, what_ifs: Sequence[tuple[str, Tables]]) -> str:
    base_cost = reference_figure(baseline, "expected_cost_musd")
    rows = [["None (baseline)", f"{base_cost:,.1f}", "", ""]]
    for label, tables in what_ifs:
        cost = reference_figure(tables, "expected_cost_musd")
        moved = "; ".join(what_moved(baseline, tables))
        rows.append([f"`{label}`", f"{cost:,.1f}", f"{cost - base_cost:+,.1f}", moved[0].upper() + moved[1:]])
    return markdown_table(["Variable", "Expected cost ($M)", "Change", "What moved"], rows)
