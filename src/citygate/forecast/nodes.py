"""Graph nodes: forecast.train and forecast.scenarios."""

from __future__ import annotations

from citygate.core.contracts import Forecast, ScenarioSet
from citygate.core.memo import cache_by_content
from citygate.core.plan import as_of, plan_year
from citygate.decision.planning import HOLDOUT_FOLDS
from citygate.forecast.scenarios import (
    DEFAULT_WEATHER_YEARS,
    build_demand_scenarios,
    select_weather_model,
    weather_candidates,
)
from citygate.forecast.series import sendout_by_sector, total_sendout, weather_daily
from citygate.forecast.train import build_forecast
from citygate.graph.model import NodeDescription, NodeKind, NodeRegistry, exec_in, exec_out, pin

SERIES_ID = "sendout_total_mmcf"
_build_forecast = cache_by_content(build_forecast)


def _read_inputs(ctx):
    """Daily send-out per sector up to the as-of day, and daily weather (which runs past it)."""
    warehouse = ctx.run.warehouse
    by_sector = sendout_by_sector(warehouse.query("SELECT date, sector, mmcf FROM fct_sendout_daily"))
    weather = weather_daily(warehouse.query("SELECT date, tavg_f, hdd65 FROM fct_weather_daily"))
    return by_sector[:as_of(warehouse).isoformat()], weather


def _train(ctx) -> None:
    ctx.input("lakehouse")
    by_sector, weather = _read_inputs(ctx)
    result = _build_forecast(total_sendout(by_sector), weather["hdd65"])
    ctx.set("forecast", Forecast(
        series_id=SERIES_ID, champion=result.champion, points=result.points,
        backtest=result.backtest, drift_psi=result.drift_psi,
    ))


def _weather_year_count(ctx) -> int:
    count = int(ctx.input("weather_year_count"))
    if count < HOLDOUT_FOLDS:
        raise ValueError(
            f"weather_year_count must be at least {HOLDOUT_FOLDS}, one weather year for each of the plan's "
            f"held-out folds, got {count}"
        )
    return count


def _scenarios(ctx) -> None:
    weather_year_count = _weather_year_count(ctx)
    ctx.input("lakehouse")
    forecast = ctx.input("forecast")
    by_sector, weather = _read_inputs(ctx)
    months = plan_year(ctx.run.warehouse)
    model_name = select_weather_model(by_sector, weather["hdd65"], months[0], weather_candidates(forecast.backtest))
    temperature_shift_f = float(ctx.input("temperature_shift_f"))
    trend_weather_years = bool(ctx.input("trend_weather_years"))

    def replay(count: int, trended: bool, reference: ScenarioSet | None = None) -> ScenarioSet:
        demand = build_demand_scenarios(
            by_sector, weather, months, model_name, weather_year_count=count,
            temperature_shift_f=temperature_shift_f, trend_weather_years=trended,
        )
        return ScenarioSet(
            months=months, weather_years=demand.weather_years, residential_mmcf=demand.residential_mmcf,
            commercial_mmcf=demand.commercial_mmcf, trend_f_per_year=demand.trend_f_per_year, reference=reference,
        )

    # Plans that replay other weather than the default are compared with it on the default's: untrended.
    replays_default = weather_year_count == DEFAULT_WEATHER_YEARS and not trend_weather_years
    reference = None if replays_default else replay(DEFAULT_WEATHER_YEARS, trended=False)
    ctx.set("scenarios", replay(weather_year_count, trend_weather_years, reference))


def register(registry: NodeRegistry) -> None:
    registry.register(NodeDescription(
        id="forecast.train", title="Forecast send-out", category="Forecast",
        tooltip="Backtests the forecasters, gates a champion, and forecasts 30 days of send-out.",
        kind=NodeKind.ACTION,
        inputs=(exec_in(), pin("lakehouse", "LakehouseBuild")),
        outputs=(exec_out(), pin("forecast", "Forecast")),
        run=_train,
    ))
    registry.register(NodeDescription(
        id="forecast.scenarios", title="Demand scenarios", category="Forecast",
        tooltip="Monthly plan-year demand under each historical weather year.",
        kind=NodeKind.ACTION,
        inputs=(
            exec_in(), pin("forecast", "Forecast"), pin("lakehouse", "LakehouseBuild"),
            pin("temperature_shift_f", "float", 0.0, "degrees F added to every weather year; negative is colder"),
            pin("weather_year_count", "int", DEFAULT_WEATHER_YEARS, "recent complete weather years to replay"),
            pin("trend_weather_years", "bool", False, "move the weather years along their warming trend"),
        ),
        outputs=(exec_out(), pin("scenarios", "ScenarioSet")),
        run=_scenarios,
    ))
