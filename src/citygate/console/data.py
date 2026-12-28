"""Read one run back from the warehouse, in the same SQL style as ``citygate.summary``.

Every function takes a warehouse and a run id and returns plain frames or dataclasses, so the console,
the chart command and the HTTP API share one copy of the queries. A table the run never wrote reads
as an empty frame: a run can be partial, and the front ends show what exists.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Any

import pandas as pd

from citygate.ask import latest_run_id
from citygate.core.contracts import EVERY_SITE, NO_SITE, SupplyPlan
from citygate.core.warehouse import Warehouse
from citygate.decision.capacity_bound import BoundSummary, summarise_capacity_bound
from citygate.decision.planning import OPTIMISED, sites_by_value
from citygate.forecast.scenarios import DEFAULT_WEATHER_YEARS
from citygate.graph.model import Primitive
from citygate.graph.values import parse_text
from citygate.report.inputs import PlanChanges, compare_plans, read_previous_run, read_snapshot
from citygate.report.sections_plan import SERVICE_TARGET, WEATHER_PLAN_LABELS

RUNS_SQL = "SELECT run_id, graph, variables_json, started_at, finished_at, status FROM runs ORDER BY started_at DESC"

# Older runs lack the flood risk, worst case or reference columns, so the columns are picked after reading.
STRATEGIES_SQL = "SELECT * FROM art_plan_strategies WHERE run_id = ? ORDER BY expected_cost_musd"
STRATEGY_COLUMNS = [
    "strategy", "expected_cost_musd", "served_fraction",
    "expected_cost_without_flood_risk_musd", "flood_risk_premium_musd", "lowest_served_fraction",
    "reference_expected_cost_musd", "reference_lowest_served_fraction",
]

PROTECTION_SQL = """
SELECT asset_id, resource, protected_cost_musd, value_musd, lowest_served_fraction
FROM art_site_protection WHERE run_id = ?"""

SERVICE_TARGET_SQL = "SELECT * FROM art_service_target WHERE run_id = ?"
BREAK_EVEN_SQL = "SELECT * FROM art_break_even WHERE run_id = ?"

WEATHER_INFORMATION_SQL = "SELECT * FROM art_weather_information WHERE run_id = ?"

# The loss is the worst plan month's, because a storm takes capacity only in the months its repairs last.
SURGE_LOSSES_SQL = """
SELECT surge_m, any_value(probability) AS probability, max(pipeline_lost) AS pipeline_lost,
    max(peaking_lost) AS peaking_lost, max(storage_lost) AS storage_lost
FROM art_capacity_surge_states WHERE run_id = ? GROUP BY surge_m ORDER BY surge_m"""

SURGE_COSTS_SQL = """
SELECT surge_m, avg(total_cost_musd) AS expected_cost_musd, avg(served_fraction) AS served_fraction
FROM art_plan_surge_outcomes WHERE run_id = ? GROUP BY surge_m"""

# Runs written before capacity ceilings lack those columns, so the columns are picked after reading.
SURGE_CASES_SQL = "SELECT * FROM art_plan_surge_outcomes WHERE run_id = ? ORDER BY weather_year, surge_m"
SURGE_CASE_COLUMNS = [
    "weather_year", "surge_m", "served_fraction",
    "capacity_bound_served_fraction", "capacity_bound_unserved_mmcf", "capacity_bound_limits",
]

# Runs written before the expected monthly flows lack those columns, so the columns are picked after reading.
PLAN_SQL = "SELECT * FROM art_supply_plan WHERE run_id = ? ORDER BY month"
PLAN_COLUMNS = [
    "month", "nomination_mmcf", "peaking_active", "mean_demand_mmcf",
    "pipeline_cap_mmcf", "peaking_cap_mmcf", "storage_cap_mmcf",
    "expected_storage_withdrawn_mmcf", "expected_storage_injected_mmcf",
    "expected_peaking_mmcf", "expected_unserved_mmcf",
]

CAPACITY_SQL = "SELECT month, pipeline, peaking, storage FROM art_capacity WHERE run_id = ? ORDER BY month"

DERATES_SQL = """
SELECT asset_id, resource, reason, sum(lost_fraction) AS lost
FROM art_capacity_derates WHERE run_id = ? GROUP BY asset_id, resource, reason ORDER BY asset_id, lost DESC"""

# Runs written before overhaul start dates have no kept_usual_date, so columns are picked after reading.
MAINTENANCE_SQL = "SELECT * FROM art_maintenance_schedule WHERE run_id = ? ORDER BY chosen_month, asset_id"
MAINTENANCE_COLUMNS = ["asset_id", "earliest_month", "latest_month", "rule_month", "chosen_month", "kept_usual_date"]

# Runs written before the warming trend lack trend_f_per_year, so the column is picked after reading.
TREND_SQL = "SELECT * FROM art_demand_scenarios WHERE run_id = ? LIMIT 1"

SCENARIO_COUNT_SQL = "SELECT count(DISTINCT scenario) AS total FROM art_demand_scenarios WHERE run_id = ?"

REDUCTION_SQL = "SELECT sum(reduction_mmcf) AS total FROM art_demand_adjustment WHERE run_id = ?"

FORECAST_SQL = """
SELECT target_date, step, point, lower_80, upper_80, lower_95, upper_95, series_id, model
FROM art_forecast_points WHERE run_id = ? ORDER BY step"""

# Runs written before the month-ahead scores lack those columns, so the columns are picked after reading.
BACKTEST_SQL = "SELECT * FROM art_forecast_backtest WHERE run_id = ? ORDER BY mase"
BACKTEST_COLUMNS = [
    "model", "horizon_days", "mase", "coverage_80", "folds", "drift_psi", "month_ahead_mape", "month_ahead_bias",
]

HEALTH_SQL = """
SELECT asset_id, predicted_rul_cycles, anomaly_score, is_alert
FROM art_asset_health WHERE run_id = ? ORDER BY predicted_rul_cycles"""

FINDINGS_SQL = """
SELECT asset_id, predicted_class, count(*) AS photos, avg(confidence) AS mean_confidence
FROM art_inspection_findings WHERE run_id = ?
GROUP BY asset_id, predicted_class ORDER BY asset_id, photos DESC"""

FLOOD_SQL = "SELECT asset_id, max_depth_m, surge_m FROM art_flood_impact WHERE run_id = ? ORDER BY max_depth_m DESC"

RECOMMENDATIONS_SQL = """
SELECT customer_id, offer_id, rank, score, enroll_probability
FROM art_recommendations WHERE run_id = ? AND customer_id = ? ORDER BY rank"""

ARTIFACTS_SQL = "SELECT artifact_id, kind, node_id, node_type FROM artifacts WHERE run_id = ? ORDER BY node_id"

LINEAGE_SQL = "SELECT artifact_id, consumed_artifact_id FROM lineage WHERE run_id = ?"

BRIEF_PATH_SQL = "SELECT any_value(path) AS path FROM art_brief_claims WHERE run_id = ?"


def plain(value: Any) -> Any:
    """A JSON-safe Python value: NaN and NaT become None, numpy scalars and dates become builtins."""
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, datetime):  # includes pandas.Timestamp
        is_plain_date = value.tzinfo is None and value.time() == time(0)  # a DATE column read back by pandas
        return value.date().isoformat() if is_plain_date else value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if hasattr(value, "item"):  # numpy scalar
        return plain(value.item())
    return value


def records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """The rows of a frame as dicts of JSON-safe values."""
    return [{column: plain(value) for column, value in row.items()} for row in frame.to_dict("records")]


def _read(warehouse: Warehouse, table: str, sql: str, *params: Any) -> pd.DataFrame:
    """The rows of ``sql``; empty when no run has written ``table`` yet."""
    return warehouse.query(sql, list(params)) if warehouse.has_table(table) else pd.DataFrame()


# --- runs ---------------------------------------------------------------------------------------


def list_runs(warehouse: Warehouse) -> pd.DataFrame:
    return _read(warehouse, "runs", RUNS_SQL)


def find_run(warehouse: Warehouse, run_id: str) -> pd.Series | None:
    runs = list_runs(warehouse)
    found = runs[runs["run_id"] == run_id] if not runs.empty else runs
    return None if found.empty else found.iloc[0]


def resolve_run_id(warehouse: Warehouse, requested: str | None) -> str | None:
    """The requested run if it exists, else the latest successful run; None when there is no such run."""
    if requested is None:
        return latest_run_id(warehouse)
    return requested if find_run(warehouse, requested) is not None else None


# --- what a run decided -------------------------------------------------------------------------


def strategies(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    found = _read(warehouse, "art_plan_strategies", STRATEGIES_SQL, run_id)
    return found if found.empty else found.reindex(columns=STRATEGY_COLUMNS)


def flood_risk_premium_musd(strategies: pd.DataFrame) -> float | None:
    """What flood risk adds to the optimised plan's expected cost; None when the run did not price it."""
    if strategies.empty:
        return None
    premium = strategies.loc[strategies["strategy"] == OPTIMISED, "flood_risk_premium_musd"].dropna()
    return None if premium.empty else float(premium.iloc[0])


def surge_cases(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    """The optimised plan's service in every weather year and surge state, beside the capacity ceiling."""
    found = _read(warehouse, "art_plan_surge_outcomes", SURGE_CASES_SQL, run_id)
    return found if found.empty else found.reindex(columns=SURGE_CASE_COLUMNS)


def capacity_ceiling(surge_cases: pd.DataFrame) -> BoundSummary | None:
    """The lowest ceiling of any case and what the service target lacks there; None for runs without ceilings."""
    return summarise_capacity_bound(surge_cases, SERVICE_TARGET)


def worst_case_is_capacity_limit(lowest_served: float | None, ceiling: BoundSummary | None) -> bool | None:
    """Whether a worst case misses the target only because no plan could serve more there, as the brief judges it.

    None when the run did not store the worst case or the ceilings.
    """
    if ceiling is None or pd.isna(lowest_served):
        return None
    return ceiling.lowest_served_fraction < SERVICE_TARGET and ceiling.is_reached_by(lowest_served)


def surge_states(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    """One row per storm-surge state the plan weighs: its chance, what it takes away and what it costs.

    The cost and served fraction are the optimised plan's means over the weather years in that state. The
    ceiling is the lowest of any weather year in that state, and NaN for runs written before ceilings.
    """
    losses = _read(warehouse, "art_capacity_surge_states", SURGE_LOSSES_SQL, run_id)
    if losses.empty:
        return losses
    costs = _read(warehouse, "art_plan_surge_outcomes", SURGE_COSTS_SQL, run_id)
    if costs.empty:
        return losses.assign(expected_cost_musd=math.nan, served_fraction=math.nan, ceiling_served_fraction=math.nan)
    cases = surge_cases(warehouse, run_id)
    ceilings = cases.groupby("surge_m")["capacity_bound_served_fraction"].min().rename("ceiling_served_fraction")
    return losses.merge(costs, on="surge_m", how="left").merge(ceilings.reset_index(), on="surge_m", how="left")


def site_protection(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    """What protecting each flooded site is worth, most valuable first, then every site at once.

    Empty for a run that did not value it. A run in which no site floods has the every-site row alone.
    """
    found = _read(warehouse, "art_site_protection", PROTECTION_SQL, run_id)
    if found.empty:
        return found
    return pd.concat([sites_by_value(found), found[found["asset_id"] == EVERY_SITE]], ignore_index=True)


def service_target(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    """What meeting the service target costs: nothing protected, then each site, cheapest first, then every site.

    Empty for a run that did not price the target. Columns beyond the known ones are kept.
    """
    found = _read(warehouse, "art_service_target", SERVICE_TARGET_SQL, run_id)
    if found.empty:
        return found
    place = found["asset_id"].map({NO_SITE: 0, EVERY_SITE: 2}).fillna(1)
    ordered = found.assign(place=place).sort_values(["place", "expected_cost_musd", "asset_id"])
    known = list(SupplyPlan.SERVICE_TARGET_COLUMNS)
    extra = [column for column in found.columns if column not in (*known, "run_id", "artifact_id")]
    return ordered.reindex(columns=known + extra).reset_index(drop=True)


def break_even(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    """The smallest move in each assumption that lets one plan meet the service target, least first.

    Empty for a run whose optimised plan meets the target, and for one written before the moves were stored.
    """
    found = _read(warehouse, "art_break_even", BREAK_EVEN_SQL, run_id)
    if found.empty:
        return found
    ordered = found.sort_values(["plan_move", "ceiling_move"], kind="stable")
    return ordered[list(SupplyPlan.BREAK_EVEN_COLUMNS)].reset_index(drop=True)


def weather_information(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    """The optimised plan beside a plan for an average winter and perfect weather foresight, in that order.

    Empty for a run that did not compare them.
    """
    found = _read(warehouse, "art_weather_information", WEATHER_INFORMATION_SQL, run_id)
    if found.empty:
        return found
    rows = found.set_index("plan").reindex(list(WEATHER_PLAN_LABELS)).dropna(how="all").reset_index()
    return rows.reindex(columns=list(SupplyPlan.WEATHER_INFORMATION_COLUMNS))


def _requested_variables(warehouse: Warehouse, run_id: str) -> dict:
    run = find_run(warehouse, run_id)
    return {} if run is None else json.loads(run["variables_json"])


def requested_weather_year_count(warehouse: Warehouse, run_id: str) -> int:
    """The weather window the run asked for. The plan scores on the default weather only when the run differs."""
    return int(_requested_variables(warehouse, run_id).get("weather_year_count", DEFAULT_WEATHER_YEARS))


def requested_weather_trend(warehouse: Warehouse, run_id: str) -> bool:
    """Whether the run asked for its weather years to be moved along the warming trend."""
    requested = _requested_variables(warehouse, run_id).get("trend_weather_years", False)
    return parse_text(str(requested), Primitive.BOOL)


def weather_trend_f_per_year(warehouse: Warehouse, run_id: str) -> float | None:
    """The warming trend the run's weather years were moved along; None when they were replayed as recorded."""
    found = _read(warehouse, "art_demand_scenarios", TREND_SQL, run_id)
    if found.empty or "trend_f_per_year" not in found or pd.isna(found["trend_f_per_year"].iloc[0]):
        return None
    return float(found["trend_f_per_year"].iloc[0])


def weather_year_count(warehouse: Warehouse, run_id: str) -> int:
    """How many weather years the run's scenarios replay, one scenario each.

    This can be fewer than the run asked for, when the data has fewer complete years. A run that stored no
    scenarios has only the variables it was given.
    """
    stored = _read(warehouse, "art_demand_scenarios", SCENARIO_COUNT_SQL, run_id)
    if not stored.empty and stored["total"].iloc[0] > 0:
        return int(stored["total"].iloc[0])
    return requested_weather_year_count(warehouse, run_id)


def plan_by_month(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    found = _read(warehouse, "art_supply_plan", PLAN_SQL, run_id)
    return found if found.empty else found.reindex(columns=PLAN_COLUMNS)


def changes_since_previous(warehouse: Warehouse, run_id: str) -> PlanChanges | None:
    """What moved since the latest earlier run of this graph with a plan, as the brief compares them.

    None when there is no such run, or when this run wrote no plan.
    """
    run = find_run(warehouse, run_id)
    if run is None or plan_by_month(warehouse, run_id).empty:
        return None
    previous = read_previous_run(warehouse, run_id, run["graph"])
    return None if previous is None else compare_plans(previous, read_snapshot(warehouse, run_id))


def capacity_by_month(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    return _read(warehouse, "art_capacity", CAPACITY_SQL, run_id)


def derates(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    return _read(warehouse, "art_capacity_derates", DERATES_SQL, run_id)


def maintenance_schedule(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    found = _read(warehouse, "art_maintenance_schedule", MAINTENANCE_SQL, run_id)
    return found if found.empty else found.reindex(columns=MAINTENANCE_COLUMNS)


def kept_usual_date_label(kept: object) -> str:
    """yes, no, or blank for a run written before the plan recorded it."""
    return "" if pd.isna(kept) else "yes" if kept else "no"


def program_reduction_mmcf(warehouse: Warehouse, run_id: str) -> float | None:
    total = _read(warehouse, "art_demand_adjustment", REDUCTION_SQL, run_id)
    if total.empty or pd.isna(total["total"].iloc[0]):
        return None
    return float(total["total"].iloc[0])


def forecast_points(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    return _read(warehouse, "art_forecast_points", FORECAST_SQL, run_id)


def backtest(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    found = _read(warehouse, "art_forecast_backtest", BACKTEST_SQL, run_id)
    return found if found.empty else found.reindex(columns=BACKTEST_COLUMNS)


def month_ahead_scores(backtest: pd.DataFrame) -> pd.DataFrame:
    """One row per model; the backtest repeats these scores on every horizon. Empty for runs without them."""
    if backtest.empty:
        return backtest
    scores = backtest[["model", "month_ahead_mape", "month_ahead_bias"]].drop_duplicates("model")
    return scores.dropna(subset=["month_ahead_mape"]).sort_values("month_ahead_mape")


def asset_health(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    return _read(warehouse, "art_asset_health", HEALTH_SQL, run_id)


def inspection_findings(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    return _read(warehouse, "art_inspection_findings", FINDINGS_SQL, run_id)


def flood_depths(warehouse: Warehouse, run_id: str) -> pd.DataFrame:
    return _read(warehouse, "art_flood_impact", FLOOD_SQL, run_id)


def recommendations(warehouse: Warehouse, run_id: str, customer_id: str) -> pd.DataFrame:
    return _read(warehouse, "art_recommendations", RECOMMENDATIONS_SQL, run_id, customer_id)


def brief_path(warehouse: Warehouse, run_id: str) -> str | None:
    found = _read(warehouse, "art_brief_claims", BRIEF_PATH_SQL, run_id)
    if found.empty or pd.isna(found["path"].iloc[0]):
        return None
    return str(found["path"].iloc[0])


# --- lineage ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Upstream:
    artifact_id: str
    kind: str
    node_type: str
    depth: int  # 1 is a direct input


@dataclass(frozen=True)
class Lineage:
    """The artifacts of one run and which artifact each one consumed."""

    artifacts: pd.DataFrame  # artifact_id, kind, node_id, node_type; empty before any run
    edges: pd.DataFrame  # artifact_id, consumed_artifact_id

    def has(self, artifact_id: str) -> bool:
        return not self.artifacts.empty and bool((self.artifacts["artifact_id"] == artifact_id).any())

    def upstream(self, artifact_id: str) -> list[Upstream]:
        """Everything ``artifact_id`` was computed from, nearest first, each artifact once."""
        if self.edges.empty or self.artifacts.empty:
            return []
        inputs: dict[str, list[str]] = {}
        for row in self.edges.itertuples():
            inputs.setdefault(row.artifact_id, []).append(row.consumed_artifact_id)
        described = self.artifacts.set_index("artifact_id")

        found: list[Upstream] = []
        seen = {artifact_id}
        frontier = [artifact_id]
        depth = 0
        while frontier:
            depth += 1
            following = []
            for current in frontier:
                for consumed in inputs.get(current, []):
                    if consumed in seen:
                        continue
                    seen.add(consumed)
                    following.append(consumed)
                    kind, node_type = ("?", "?")
                    if consumed in described.index:
                        kind, node_type = described.loc[consumed, ["kind", "node_type"]]
                    found.append(Upstream(consumed, str(kind), str(node_type), depth))
            frontier = following
        return found


def load_lineage(warehouse: Warehouse, run_id: str) -> Lineage:
    return Lineage(
        _read(warehouse, "artifacts", ARTIFACTS_SQL, run_id), _read(warehouse, "lineage", LINEAGE_SQL, run_id)
    )


def artifact_run_id(warehouse: Warehouse, artifact_id: str) -> str | None:
    """The run that produced an artifact; artifact ids are random, so one id names one run."""
    if not warehouse.has_table("artifacts"):
        return None
    found = warehouse.query("SELECT run_id FROM artifacts WHERE artifact_id = ?", [artifact_id])
    return None if found.empty else str(found["run_id"].iloc[0])


# --- the whole run, for the console --------------------------------------------------------------


@dataclass(frozen=True)
class RunView:
    """Everything the console shows for one run, read once so the warehouse file is not held open."""

    run_id: str
    strategies: pd.DataFrame
    plan: pd.DataFrame
    derates: pd.DataFrame
    maintenance: pd.DataFrame
    reduction_mmcf: float | None
    forecast: pd.DataFrame
    backtest: pd.DataFrame
    health: pd.DataFrame
    findings: pd.DataFrame
    flood: pd.DataFrame
    surge_states: pd.DataFrame
    capacity_ceiling: BoundSummary | None
    site_protection: pd.DataFrame
    service_target: pd.DataFrame
    break_even: pd.DataFrame
    weather_information: pd.DataFrame
    weather_year_count: int  # the years the scenarios replayed
    requested_weather_year_count: int
    trended_weather_years: bool
    lineage: Lineage
    changes: PlanChanges | None  # None without an earlier run to compare with


def load_run(warehouse: Warehouse, run_id: str) -> RunView:
    return RunView(
        run_id=run_id,
        strategies=strategies(warehouse, run_id),
        plan=plan_by_month(warehouse, run_id),
        derates=derates(warehouse, run_id),
        maintenance=maintenance_schedule(warehouse, run_id),
        reduction_mmcf=program_reduction_mmcf(warehouse, run_id),
        forecast=forecast_points(warehouse, run_id),
        backtest=backtest(warehouse, run_id),
        health=asset_health(warehouse, run_id),
        findings=inspection_findings(warehouse, run_id),
        flood=flood_depths(warehouse, run_id),
        surge_states=surge_states(warehouse, run_id),
        capacity_ceiling=capacity_ceiling(surge_cases(warehouse, run_id)),
        site_protection=site_protection(warehouse, run_id),
        service_target=service_target(warehouse, run_id),
        break_even=break_even(warehouse, run_id),
        weather_information=weather_information(warehouse, run_id),
        weather_year_count=weather_year_count(warehouse, run_id),
        requested_weather_year_count=requested_weather_year_count(warehouse, run_id),
        trended_weather_years=requested_weather_trend(warehouse, run_id),
        lineage=load_lineage(warehouse, run_id),
        changes=changes_since_previous(warehouse, run_id),
    )
