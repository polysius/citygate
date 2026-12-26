"""Train the forecasters, backtest them, pick the champion and forecast the next 30 days."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from citygate.forecast.backtest import CALIBRATION_DAYS, ModelFactory, calibration_halfwidths, run_backtest
from citygate.forecast.drift import hdd_drift_psi
from citygate.forecast.models import GradientBoosting, HddRegression, SeasonalNaive, predict_path
from citygate.forecast.promote import Decision, choose_champion
from citygate.forecast.series import known_weather

FORECAST_DAYS = 30
INTERVAL_LEVELS = (0.8, 0.95)

# Simplest first: the champion gate walks this order and each model must beat the one before it.
MODEL_FACTORIES: dict[str, ModelFactory] = {
    "seasonal_naive": SeasonalNaive,
    "hdd_regression": HddRegression,
    "gbm_weather": lambda: GradientBoosting(use_history=False),
    "gbm": GradientBoosting,
}


@dataclass(frozen=True)
class ForecastResult:
    champion: str
    points: pd.DataFrame
    backtest: pd.DataFrame
    decisions: list[Decision]
    drift_psi: float


def forecast_with_intervals(
    factory: ModelFactory, sendout: pd.Series, hdd: pd.Series, horizon: int = FORECAST_DAYS
) -> pd.DataFrame:
    """Point forecasts for the ``horizon`` days after the last send-out day, with conformal bounds.

    ``hdd`` is observed weather covering ``sendout``; anything it holds after the last send-out day
    is ignored, and normals stand in for it. Half-widths come from a model fitted without the last
    year and scored on that year, under the same weather rule. The points come from a model refitted
    on every day, so the forecast uses the freshest data.

    Send-out must end on a month end. A month cut short was spread using weather after the cut.
    """
    origin = sendout.index[-1]
    if not origin.is_month_end:
        raise ValueError(f"send-out must end on a month end, not {origin.date()}")
    steps = list(range(1, horizon + 1))
    train = sendout.iloc[:-CALIBRATION_DAYS]
    calibration_model = factory().fit(train, hdd.reindex(train.index))
    widths = calibration_halfwidths(
        calibration_model, sendout, known_weather(hdd[: train.index[-1]], origin),
        sendout.index[-CALIBRATION_DAYS:], steps, INTERVAL_LEVELS,
    )
    model = factory().fit(sendout, hdd.reindex(sendout.index))
    outlook = known_weather(hdd[:origin], origin + pd.Timedelta(days=horizon))
    point = predict_path(model, sendout, outlook, origin, horizon)
    relative = {level: np.array([widths[level][s] for s in steps]) for level in INTERVAL_LEVELS}
    return pd.DataFrame({
        "target_date": [d.date() for d in pd.date_range(origin + pd.Timedelta(days=1), periods=horizon)],
        "step": steps,
        "point": point,
        "lower_80": point * (1 - relative[0.8]),
        "upper_80": point * (1 + relative[0.8]),
        "lower_95": point * (1 - relative[0.95]),
        "upper_95": point * (1 + relative[0.95]),
    })


def build_forecast(sendout: pd.Series, observed_hdd: pd.Series, horizon: int = FORECAST_DAYS) -> ForecastResult:
    """Backtest every model, gate a champion, and forecast ``horizon`` days with it.

    The forecast is made at the end of the last send-out day, so weather observed after that day
    is dropped even when the gold tables hold it.
    """
    hdd = observed_hdd[: sendout.index[-1]]
    result = run_backtest(list(MODEL_FACTORIES.values()), sendout, hdd)
    by_model = result.scores.groupby("model")
    champion, decisions = choose_champion(
        by_model["mase"].mean().to_dict(), list(MODEL_FACTORIES),
        coverage_by_model=by_model["coverage_80"].min().to_dict(),
    )
    points = forecast_with_intervals(MODEL_FACTORIES[champion], sendout, hdd, horizon)
    drift = hdd_drift_psi(hdd)
    return ForecastResult(champion, points, result.scores, decisions, drift)
