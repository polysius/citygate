"""What one run decided, read back from the warehouse and printed for a person."""

from __future__ import annotations

import pandas as pd
from rich.console import Console
from rich.table import Table

from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse

STRATEGIES_SQL = """
SELECT strategy, expected_cost_musd, served_fraction, flood_risk_premium_musd
FROM art_plan_strategies WHERE run_id = ? ORDER BY expected_cost_musd"""

PLAN_SQL = """
SELECT month, nomination_mmcf, peaking_active, pipeline_cap_mmcf, peaking_cap_mmcf
FROM art_supply_plan WHERE run_id = ? ORDER BY month"""

DERATES_SQL = """
SELECT asset_id, resource, reason, sum(lost_fraction) AS lost
FROM art_capacity_derates WHERE run_id = ? GROUP BY asset_id, resource, reason ORDER BY asset_id, lost DESC"""

MAINTENANCE_SQL = """
SELECT asset_id, earliest_month, latest_month, rule_month, chosen_month, kept_usual_date
FROM art_maintenance_schedule WHERE run_id = ? ORDER BY chosen_month, asset_id"""

REDUCTION_SQL = "SELECT sum(reduction_mmcf) AS total FROM art_demand_adjustment WHERE run_id = ?"

BRIEF_SQL = "SELECT any_value(path) AS path FROM art_brief_claims WHERE run_id = ?"


def _rows(warehouse: Warehouse, table: str, sql: str, run_id: str) -> pd.DataFrame:
    """The rows of ``sql`` for this run; empty when no run has written ``table`` yet."""
    return warehouse.query(sql, [run_id]) if warehouse.has_table(table) else pd.DataFrame()


def print_run_summary(settings: Settings, run_id: str, console: Console) -> None:
    with Warehouse(settings.warehouse_path, read_only=True) as warehouse:
        run = warehouse.query("SELECT status, variables_json FROM runs WHERE run_id = ?", [run_id]).iloc[0]
        console.print(f"\n[bold]Run {run_id}[/bold]: {run['status']}  variables {run['variables_json']}")

        strategies = _rows(warehouse, "art_plan_strategies", STRATEGIES_SQL, run_id)
        if not strategies.empty:
            table = Table("strategy", "expected cost ($M)", "served", "flood risk ($M)", title="Supply plan")
            for row in strategies.itertuples():
                # Held-out strategies are not refitted without floods, so they have no premium.
                premium = "" if pd.isna(row.flood_risk_premium_musd) else f"{row.flood_risk_premium_musd:,.2f}"
                table.add_row(row.strategy, f"{row.expected_cost_musd:,.1f}", f"{row.served_fraction:.2%}", premium)
            console.print(table)

        plan = _rows(warehouse, "art_supply_plan", PLAN_SQL, run_id)
        if not plan.empty:
            table = Table("month", "nomination (MMcf)", "peaking", "pipeline cap", "peaking cap", title="By month")
            for row in plan.itertuples():
                table.add_row(
                    str(row.month)[:7], f"{row.nomination_mmcf:,.0f}", "yes" if row.peaking_active else "",
                    f"{row.pipeline_cap_mmcf:,.0f}", f"{row.peaking_cap_mmcf:,.0f}",
                )
            console.print(table)

        derates = _rows(warehouse, "art_capacity_derates", DERATES_SQL, run_id)
        if not derates.empty:
            table = Table(
                "asset", "resource", "asset-months lost", "reason",
                title="Capacity derates (movable overhauls are listed under Turbine overhauls)",
            )
            for row in derates.itertuples():
                table.add_row(row.asset_id, row.resource, f"{row.lost:.2f}", str(row.reason))
            console.print(table)

        maintenance = _rows(warehouse, "art_maintenance_schedule", MAINTENANCE_SQL, run_id)
        if not maintenance.empty:
            table = Table(
                "asset", "earliest", "latest", "usual month", "chosen month", "kept usual date",
                title="Turbine overhauls",
            )
            for row in maintenance.itertuples():
                months = (row.earliest_month, row.latest_month, row.rule_month, row.chosen_month)
                # The plan can start a job earlier in its usual month, so the months alone can hide a move.
                kept = "yes" if row.kept_usual_date else "no"
                table.add_row(row.asset_id, *(str(month)[:7] for month in months), kept)
            console.print(table)

        reduction = _rows(warehouse, "art_demand_adjustment", REDUCTION_SQL, run_id)
        if not reduction.empty and reduction["total"].notna().all():
            console.print(f"Efficiency programs remove {reduction['total'].iloc[0]:,.0f} MMcf of residential demand.")

        brief = _rows(warehouse, "art_brief_claims", BRIEF_SQL, run_id)
        if not brief.empty and brief["path"].notna().all():
            console.print(f"[bold]Brief:[/bold] {brief['path'].iloc[0]}")
