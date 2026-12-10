"""Graph nodes of the decision module: the supply plan and the revenue variance."""

import pandas as pd

from citygate.core.contracts import VarianceReport
from citygate.decision.planning import plan_supply
from citygate.decision.variance import SECTORS, explain_last_gas_year
from citygate.graph.model import NodeDescription, NodeKind, NodeRegistry, exec_in, exec_out, pin

# The solver stops here and the plan reports how far from optimal it may be.
PLAN_TIME_LIMIT_SECONDS = 25.0


def _run_plan(ctx) -> None:
    ctx.input("lakehouse")  # orders the run after the build and records lineage
    gas_monthly = ctx.run.warehouse.query("SELECT month, citygate_price FROM fct_gas_monthly ORDER BY month")
    plan = plan_supply(
        scenarios=ctx.input("scenarios"),
        adjustment=ctx.input("adjustment"),
        terms=ctx.input("terms"),
        capacity=ctx.input("capacity"),
        gas_monthly=gas_monthly,
        time_limit_seconds=PLAN_TIME_LIMIT_SECONDS,
    )
    ctx.set("plan", plan)


def monthly_table(weather_daily: pd.DataFrame, gas_monthly: pd.DataFrame) -> pd.DataFrame:
    """Gas deliveries and prices by month with that month's heating degree days.

    Months whose weather is missing for some days are dropped, because partial HDD would bias the fit.
    """
    weather = weather_daily.assign(month=pd.to_datetime(weather_daily["date"]).dt.to_period("M").dt.to_timestamp())
    by_month = weather.groupby("month").agg(hdd=("hdd65", "sum"), days=("date", "size"))
    by_month = by_month[by_month["days"] == by_month.index.days_in_month]

    gas = gas_monthly.assign(month=pd.to_datetime(gas_monthly["month"])).set_index("month")
    columns = [f"{s}_mmcf" for s in SECTORS] + [f"{s}_price" for s in SECTORS]
    table = gas[columns].join(by_month[["hdd"]], how="inner")
    table["days_in_month"] = table.index.days_in_month
    return table


def _run_variance(ctx) -> None:
    ctx.input("lakehouse")
    warehouse = ctx.run.warehouse
    weather = warehouse.query("SELECT date, hdd65 FROM fct_weather_daily")
    gas = warehouse.query(
        "SELECT month, residential_mmcf, commercial_mmcf, residential_price, commercial_price FROM fct_gas_monthly"
    )
    effects = explain_last_gas_year(monthly_table(weather, gas))
    frame = pd.DataFrame({
        "month": effects.index.date,
        "weather_effect_musd": effects["weather"].to_numpy(),
        "volume_effect_musd": effects["volume"].to_numpy(),
        "mix_effect_musd": effects["mix"].to_numpy(),
        "price_effect_musd": effects["price"].to_numpy(),
        "total_variance_musd": effects["total_variance"].to_numpy(),
    })
    ctx.set("variance", VarianceReport(frame=frame))


def register(registry: NodeRegistry) -> None:
    registry.register(NodeDescription(
        id="decision.plan",
        title="Supply plan",
        category="Decision",
        tooltip="Choose pipeline nominations and peaking contracts that minimise expected cost over the scenarios.",
        kind=NodeKind.ACTION,
        inputs=(
            exec_in(),
            pin("scenarios", "ScenarioSet"),
            pin("adjustment", "DemandAdjustment"),
            pin("terms", "SupplyTerms"),
            pin("capacity", "Capacity"),
            pin("lakehouse", "LakehouseBuild"),
        ),
        outputs=(exec_out(), pin("plan", "SupplyPlan")),
        run=_run_plan,
    ))
    registry.register(NodeDescription(
        id="decision.variance",
        title="Revenue variance",
        category="Decision",
        tooltip="Split last gas year's revenue miss into weather, volume, mix and price effects.",
        kind=NodeKind.ACTION,
        inputs=(exec_in(), pin("lakehouse", "LakehouseBuild")),
        outputs=(exec_out(), pin("variance", "VarianceReport")),
        run=_run_variance,
    ))
