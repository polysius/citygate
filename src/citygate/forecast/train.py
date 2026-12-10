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

    Half-widths come from a model fitted without the last year and scored on that year. The points
    come from a model refitted on every day, so the forecast uses the freshest data.
    """
    steps = list(range(1, horizon + 1))
    calibration_model = factory().fit(sendout.iloc[:-CALIBRATION_DAYS], hdd.reindex(sendout.index[:-CALIBRATION_DAYS]))
    widths = calibration_halfwidths(
        calibration_model, sendout, hdd, sendout.index[-CALIBRATION_DAYS:], steps, INTERVAL_LEVELS
    )
    model = factory().fit(sendout, hdd.reindex(sendout.index))
    origin = sendout.index[-1]
    point = predict_path(model, sendout, hdd, origin, horizon)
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

    ``observed_hdd`` may reach past the last send-out day. Those days are used as the weather
    forecast; days beyond them get the day-of-year normal.
    """
    hdd = known_weather(observed_hdd, sendout.index[-1] + pd.Timedelta(days=horizon))
    result = run_backtest(list(MODEL_FACTORIES.values()), sendout, hdd)
    by_model = result.scores.groupby("model")
    champion, decisions = choose_champion(
        by_model["mase"].mean().to_dict(), list(MODEL_FACTORIES),
        coverage_by_model=by_model["coverage_80"].min().to_dict(),
    )
    points = forecast_with_intervals(MODEL_FACTORIES[champion], sendout, hdd, horizon)
    drift = hdd_drift_psi(observed_hdd[observed_hdd.index <= sendout.index[-1]])
    return ForecastResult(champion, points, result.scores, decisions, drift)
