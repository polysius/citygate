"""Rolling-origin backtest of every forecaster at several horizons.

For a horizon ``h`` each test day is forecast from the origin ``h`` days earlier, so every model is
scored on the same targets. MASE uses the 7-day seasonal-naive error on the fold's training slice as
its scale. Intervals are split-conformal: half-widths from calibration residuals, scored on test days.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from citygate.forecast.conformal import conformal_halfwidths
from citygate.forecast.metrics import interval_coverage, mase, mase_scale
from citygate.forecast.models import SEASONAL_PERIOD_DAYS, Forecaster
from citygate.forecast.splits import Fold, generate_folds

HORIZONS = (1, 7, 30)
N_FOLDS = 6
TEST_DAYS = 3 * 365
CALIBRATION_DAYS = 365  # a full year, so calibration residuals see every season
LEVEL = 0.8

ModelFactory = Callable[[], Forecaster]


@dataclass(frozen=True)
class BacktestResult:
    scores: pd.DataFrame  # BACKTEST_COLUMNS of the Forecast artifact
    predictions: pd.DataFrame  # one row per model, horizon and test day
    folds: list[Fold]


def calibration_halfwidths(
    model: Forecaster, sendout: pd.Series, hdd: pd.Series, targets: pd.DatetimeIndex,
    steps: Sequence[int], levels: Sequence[float],
) -> dict[float, dict[int, float]]:
    """``{level: {step: relative half-width}}`` from the model's errors on ``targets``.

    Errors are taken relative to the forecast because send-out swings several-fold between summer
    and winter, and one absolute width would be too loose in July and too tight in January.
    """
    actual = sendout.reindex(targets).to_numpy()
    forecasts = [model.predict_batch(sendout, hdd, targets - pd.Timedelta(days=s), s) for s in steps]
    residuals = np.column_stack([np.abs(actual - point) / point for point in forecasts])
    by_level = conformal_halfwidths(residuals, levels)
    return {level: dict(zip(steps, widths, strict=True)) for level, widths in by_level.items()}


def _score_fold(
    factory: ModelFactory, fold: Fold, sendout: pd.Series, hdd: pd.Series, horizons: Sequence[int],
) -> list[dict]:
    train = sendout.iloc[: fold.fit_end + 1]
    model = factory().fit(train, hdd.reindex(train.index))
    scale = mase_scale(train.to_numpy(), SEASONAL_PERIOD_DAYS)
    calibration = sendout.index[fold.calibration_start : fold.train_end + 1]
    widths = calibration_halfwidths(model, sendout, hdd, calibration, horizons, (LEVEL,))[LEVEL]
    targets = sendout.index[fold.test_start : fold.test_end]
    rows = []
    for horizon in horizons:
        point = model.predict_batch(sendout, hdd, targets - pd.Timedelta(days=horizon), horizon)
        rows.append({
            "model": model.name, "horizon_days": horizon, "fold": fold.fold_id, "target_date": targets,
            "actual": sendout.reindex(targets).to_numpy(), "point": point,
            "relative_halfwidth_80": widths[horizon], "scale": scale,
        })
    return rows


def run_backtest(
    factories: Sequence[ModelFactory], sendout: pd.Series, hdd: pd.Series, *,
    horizons: Sequence[int] = HORIZONS, n_folds: int = N_FOLDS, test_days: int = TEST_DAYS,
    calibration_days: int = CALIBRATION_DAYS,
) -> BacktestResult:
    folds = generate_folds(
        len(sendout), n_folds, test_days // n_folds, purge_size=max(horizons), calibration_size=calibration_days
    )
    frames, fold_scores = [], []
    for factory in factories:
        for fold in folds:
            for row in _score_fold(factory, fold, sendout, hdd, horizons):
                frame = pd.DataFrame(row)
                frame["lower_80"] = frame["point"] * (1 - frame["relative_halfwidth_80"])
                frame["upper_80"] = frame["point"] * (1 + frame["relative_halfwidth_80"])
                frames.append(frame)
                fold_scores.append({
                    "model": row["model"], "horizon_days": row["horizon_days"],
                    "mase": mase(frame["actual"].to_numpy(), frame["point"].to_numpy(), row["scale"]),
                })
    predictions = pd.concat(frames, ignore_index=True)
    return BacktestResult(_summarise(predictions, pd.DataFrame(fold_scores)), predictions, folds)


def _summarise(predictions: pd.DataFrame, fold_scores: pd.DataFrame) -> pd.DataFrame:
    """One row per model and horizon: mean MASE over folds and pooled 80 percent coverage."""
    rows = []
    for (model, horizon), group in predictions.groupby(["model", "horizon_days"], sort=False):
        mases = fold_scores[(fold_scores["model"] == model) & (fold_scores["horizon_days"] == horizon)]["mase"]
        rows.append({
            "model": model, "horizon_days": horizon, "mase": float(mases.mean()),
            "coverage_80": interval_coverage(
                group["actual"].to_numpy(), group["lower_80"].to_numpy(), group["upper_80"].to_numpy()
            ),
            "folds": len(mases),
        })
    return pd.DataFrame(rows)
