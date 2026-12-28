"""What the brief is built from: every artifact a run produces, and the facts about the run itself."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from citygate.core.catalog import SOURCES
from citygate.core.contracts import (
    AssetHealth,
    Capacity,
    DemandAdjustment,
    FloodImpact,
    Forecast,
    InspectionFindings,
    Recommendations,
    ScenarioSet,
    SupplyPlan,
    SupplyTerms,
    VarianceReport,
)
from citygate.core.warehouse import Warehouse
from citygate.decision.planning import OPTIMISED, OPTIMISED_OUT_OF_SAMPLE
from citygate.report.evidence import sql_literal
from citygate.report.fmt import month_key

# Daily send-out is a gold table rather than a raw source, so it is not in SOURCES.
SENDOUT_SOURCE = "sendout_daily"

# A month's nomination has moved between two runs when it differs by more than either of these.
MOVED_MMCF = 100.0
MOVED_FRACTION = 0.01


def default_source_provenance() -> dict[str, str]:
    """Provenance of every source the twin loads, from the catalog, plus the derived daily send-out."""
    provenance = {source.name: source.provenance.value for source in SOURCES}
    provenance[SENDOUT_SOURCE] = "derived"
    return provenance


@dataclass(frozen=True)
class BriefArtifacts:
    plan: SupplyPlan
    forecast: Forecast
    scenarios: ScenarioSet
    capacity: Capacity
    adjustment: DemandAdjustment
    terms: SupplyTerms
    health: AssetHealth
    findings: InspectionFindings
    flood: FloodImpact
    recommendations: Recommendations
    variance: VarianceReport


@dataclass(frozen=True)
class PlanSnapshot:
    """What one run planned and was given, as far as two runs are compared."""

    run_id: str
    variables: Mapping[str, object]
    by_month: pd.DataFrame
    maintenance: pd.DataFrame
    strategy_outcomes: pd.DataFrame
    surge_outcomes: pd.DataFrame


def previous_run_sql(run_id: str, graph_name: str) -> str:
    """The latest run of the same graph that started before ``run_id``, finished ok and wrote a plan."""
    return (
        "SELECT r.run_id AS value\nFROM runs AS r\n"
        f"WHERE r.graph = {sql_literal(graph_name)}\n"
        "  AND r.status = 'ok'\n"
        f"  AND r.started_at < (SELECT started_at FROM runs WHERE run_id = {sql_literal(run_id)})\n"
        "  AND EXISTS (SELECT 1 FROM art_supply_plan AS p WHERE p.run_id = r.run_id)\n"
        "ORDER BY r.started_at DESC\nLIMIT 1"
    )


def read_previous_run(warehouse: Warehouse, run_id: str, graph_name: str) -> PlanSnapshot | None:
    """The plan of the run before ``run_id``, or None when the warehouse holds none."""
    if not warehouse.has_table("art_supply_plan"):
        return None
    found = warehouse.query(previous_run_sql(run_id, graph_name))
    if found.empty:
        return None
    return read_snapshot(warehouse, str(found["value"].iloc[0]))


def read_snapshot(warehouse: Warehouse, run_id: str) -> PlanSnapshot:
    """What a stored run planned and was given. A part the run did not write reads as an empty frame."""

    def rows(table: str) -> pd.DataFrame:
        # A table no run has needed yet, such as surge outcomes, does not exist.
        if not warehouse.has_table(table):
            return pd.DataFrame()
        return warehouse.query(f"SELECT * FROM {table} WHERE run_id = ?", [run_id])

    variables = warehouse.query("SELECT variables_json FROM runs WHERE run_id = ?", [run_id])
    return PlanSnapshot(
        run_id=run_id,
        variables=json.loads(variables["variables_json"].iloc[0]),
        by_month=rows("art_supply_plan"),
        maintenance=rows("art_maintenance_schedule"),
        strategy_outcomes=rows("art_plan_strategy_outcomes"),
        surge_outcomes=rows("art_plan_surge_outcomes"),
    )


# --- what moved between two runs --------------------------------------------------------------------
# The brief cites these figures with SQL; the console and the API read them from ``compare_plans``.


def shared_months(previous: PlanSnapshot, current: PlanSnapshot) -> pd.DataFrame:
    """One row per month both runs plan, with each column of both."""

    def keyed(run: PlanSnapshot) -> pd.DataFrame:
        return run.by_month.assign(key=run.by_month["month"].map(month_key))

    return keyed(previous).merge(keyed(current), on="key", suffixes=("_prev", "_cur")).sort_values("key")


def moved_months(previous: PlanSnapshot, current: PlanSnapshot) -> pd.DataFrame:
    """The shared months whose pipeline nomination moved."""
    shared = shared_months(previous, current)
    change = (shared["nomination_mmcf_cur"] - shared["nomination_mmcf_prev"]).abs()
    return shared[(change > MOVED_MMCF) | (change > MOVED_FRACTION * shared["nomination_mmcf_prev"])]


def peaking_changes(previous: PlanSnapshot, current: PlanSnapshot) -> tuple[list[str], list[str]]:
    """The months, as YYYY-MM, in which peaking was added and dropped."""
    shared = shared_months(previous, current)
    was, now = shared["peaking_active_prev"].astype(bool), shared["peaking_active_cur"].astype(bool)
    return list(shared.loc[now & ~was, "key"]), list(shared.loc[was & ~now, "key"])


def overhaul_months(run: PlanSnapshot) -> dict[str, str]:
    """The month each scheduled overhaul starts, as YYYY-MM, by asset."""
    return {str(row.asset_id): month_key(row.chosen_month) for row in run.maintenance.itertuples()}


def overhaul_changes(previous: PlanSnapshot, current: PlanSnapshot) -> list[tuple[str, str | None, str | None]]:
    """Each asset whose overhaul starts in another month, or is scheduled by only one run: before and after."""
    before, after = overhaul_months(previous), overhaul_months(current)
    return [
        (asset, before.get(asset), after.get(asset))
        for asset in sorted(before.keys() | after.keys())
        if before.get(asset) != after.get(asset)
    ]


def cost_strategy(previous: PlanSnapshot, current: PlanSnapshot) -> str:
    """Which costing of the optimised plan to compare.

    The bottom line judges the plan on held-out weather, so that one is compared where both runs have it.
    """
    held_out = all(
        OPTIMISED_OUT_OF_SAMPLE in set(run.strategy_outcomes.get("strategy", ())) for run in (previous, current)
    )
    return OPTIMISED_OUT_OF_SAMPLE if held_out else OPTIMISED


def stored_figure(rows: pd.DataFrame, column: str, how: str) -> float | None:
    """One figure over a run's rows, as SQL computes it; None when the run stored no value.

    Without this check pandas sums no values to 0 and averages them to NaN.
    """
    if column not in rows or rows[column].isna().all():
        return None
    return float(rows[column].agg(how))


def expected_cost_musd(run: PlanSnapshot, strategy: str) -> float | None:
    """The mean cost over the weather years; None when the run did not store that strategy."""
    outcomes = run.strategy_outcomes
    if "strategy" not in outcomes:
        return None
    return stored_figure(outcomes[outcomes["strategy"] == strategy], "total_cost_musd", "mean")


def lowest_served_fraction(run: PlanSnapshot) -> float | None:
    """The lowest served fraction in any fitted weather year and surge; None when the run did not store them."""
    return stored_figure(run.surge_outcomes, "served_fraction", "min")


def setting_text(value: object) -> str:
    """A stored setting as ``json_extract_string`` returns it."""
    return value if isinstance(value, str) else json.dumps(value, default=str, sort_keys=True)


def _same_setting(before: object, after: object) -> bool:
    """The command line stores "2" where the API may store 2.0, and both are the same setting."""
    texts = [setting_text(value).strip().lower() for value in (before, after)]
    try:
        return float(texts[0]) == float(texts[1])
    except ValueError:
        return texts[0] == texts[1]


def changed_settings(previous: PlanSnapshot, current: PlanSnapshot) -> list[str]:
    before, after = previous.variables, current.variables
    return sorted(
        name for name in before.keys() | after.keys()
        if name not in before or name not in after or not _same_setting(before[name], after[name])
    )


@dataclass(frozen=True)
class BeforeAfter:
    """One figure in the previous run and in this one; None where that run did not store it."""

    before: float | None
    after: float | None

    @property
    def change(self) -> float | None:
        return None if self.before is None or self.after is None else self.after - self.before


@dataclass(frozen=True)
class PlanChanges:
    """What moved between the previous run and this one. Months are YYYY-MM."""

    previous_run_id: str
    moved_months: list[tuple[str, BeforeAfter]]  # the pipeline nomination, MMcf
    peaking_added: list[str]
    peaking_dropped: list[str]
    moved_overhauls: list[tuple[str, str | None, str | None]]  # asset, month before, month after
    cost_on_held_out_weather: bool
    expected_cost_musd: BeforeAfter
    lowest_served_fraction: BeforeAfter
    demand_mmcf: BeforeAfter  # expected, over the plan year
    citygate_price: BeforeAfter  # mean over the plan months, $ per Mcf
    changed_settings: list[tuple[str, str | None, str | None]]  # name, before, after; None means the default
    # The first and last month the previous run planned, when the two runs plan different months.
    previous_plan_span: tuple[str, str] | None


def compare_plans(previous: PlanSnapshot, current: PlanSnapshot) -> PlanChanges:
    """Set two runs side by side. It does not say which input moved which part of the plan."""
    strategy = cost_strategy(previous, current)
    added, dropped = peaking_changes(previous, current)
    before_months, after_months = (sorted(run.by_month["month"].map(month_key)) for run in (previous, current))

    def setting(run: PlanSnapshot, name: str) -> str | None:
        return setting_text(run.variables[name]) if name in run.variables else None

    def over_the_year(column: str, how: str) -> BeforeAfter:
        return BeforeAfter(*(stored_figure(run.by_month, column, how) for run in (previous, current)))

    return PlanChanges(
        previous_run_id=previous.run_id,
        moved_months=[
            (month.key, BeforeAfter(float(month.nomination_mmcf_prev), float(month.nomination_mmcf_cur)))
            for month in moved_months(previous, current).itertuples()
        ],
        peaking_added=added,
        peaking_dropped=dropped,
        moved_overhauls=overhaul_changes(previous, current),
        cost_on_held_out_weather=strategy == OPTIMISED_OUT_OF_SAMPLE,
        expected_cost_musd=BeforeAfter(*(expected_cost_musd(run, strategy) for run in (previous, current))),
        lowest_served_fraction=BeforeAfter(*(lowest_served_fraction(run) for run in (previous, current))),
        demand_mmcf=over_the_year("mean_demand_mmcf", "sum"),
        citygate_price=over_the_year("citygate_price", "mean"),
        changed_settings=[
            (name, setting(previous, name), setting(current, name))
            for name in changed_settings(previous, current)
        ],
        previous_plan_span=None if before_months == after_months else (before_months[0], before_months[-1]),
    )


@dataclass(frozen=True)
class BriefContext:
    run_id: str
    graph_name: str
    as_of: date
    variables: Mapping[str, object] = field(default_factory=dict)
    source_provenance: Mapping[str, str] = field(default_factory=default_source_provenance)
    previous_run: PlanSnapshot | None = None
