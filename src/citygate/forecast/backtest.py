"""Rolling-origin backtest of every forecaster at several horizons.

For a horizon ``h`` each test day is forecast from the origin ``h`` days earlier, so every model is
scored on the same targets, and sees the weather it would have had then: observed up to the origin
and the day-of-year normal after it (``series.known_weather``). No archive of weather forecasts is
available, so not even the next day's temperature counts as known; standing actual temperatures in
for one would score every model on perfect foresight. The normals come from the fold's training
slice, the one history that precedes all of the fold's origins. MASE uses the 7-day seasonal-naive
error on the fold's training slice as its scale. Intervals are split-conformal: half-widths from
calibration residuals, scored on test days.

Two more scores are reported beside it.

``mase_known_weather`` is a diagnostic: the same forecasts handed the actual temperatures of the
target days. It says how well a model turns weather into demand, never how well it forecasts, so it
plays no part in choosing the champion. Demand scenarios supply their own weather and do use it.

No score reads send-out or weather from after its origin. Daily send-out is a monthly total spread
over its days by HDD, so a day's value depends on the weather of its whole month. From an origin
inside a month the models read send-out only through the previous month end, though weather up to the
origin is known. A fold's interval widths come only from calibration days whose month was over at
its first test origin.

``month_ahead_mape`` forecasts each calendar month whole from the eve of its first day, when a
utility nominates the month's supply, and compares the sum with the real published monthly total.
For this score the model is refitted every third month on everything known on that eve, and each
forecast reads send-out and weather up to its own eve. A fold's model ends more than a year before
some of the fold's months, so scoring months with it would charge the model for demand trends that a
forecaster at the eve has seen. A daily score partly measures how the monthly total was spread over
the days. A month's days sum to the published figure exactly, so this score does not.
``month_ahead_bias`` keeps the sign of the same monthly errors, which MAPE hides: it is positive when a
model over-forecasts months on average.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from citygate.forecast.conformal import conformal_halfwidths
from citygate.forecast.metrics import interval_coverage, mase, mase_scale
from citygate.forecast.models import SEASONAL_PERIOD_DAYS, Forecaster, predict_path
from citygate.forecast.series import known_weather, sendout_known_through
from citygate.forecast.splits import Fold, generate_folds

HORIZONS = (1, 7, 30)
N_FOLDS = 6
TEST_DAYS = 3 * 365
CALIBRATION_DAYS = 365  # a full year, so calibration residuals see every season
LEVEL = 0.8
MONTHS_PER_REFIT = 3  # refitting every month costs more than the train node's time budget allows

ModelFactory = Callable[[], Forecaster]


@dataclass(frozen=True)
class BacktestResult:
    scores: pd.DataFrame  # BACKTEST_COLUMNS of the Forecast artifact
    predictions: pd.DataFrame  # one row per model, horizon and test day
    months: pd.DataFrame  # one row per model and month forecast from its eve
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
    model: Forecaster, fold: Fold, sendout: pd.Series, hdd: pd.Series, outlook: pd.Series, horizons: Sequence[int],
) -> list[pd.DataFrame]:
    """The fitted model's test-day forecasts, one frame per horizon."""
    scale = mase_scale(sendout.iloc[: fold.fit_end + 1].to_numpy(), SEASONAL_PERIOD_DAYS)
    calibration = sendout.index[fold.calibration_start : fold.train_end + 1]
    first_origin = sendout.index[[fold.test_start]] - pd.Timedelta(days=max(horizons))
    calibration = calibration[calibration <= sendout_known_through(first_origin)[0]]
    widths = calibration_halfwidths(model, sendout, outlook, calibration, horizons, (LEVEL,))[LEVEL]
    targets = sendout.index[fold.test_start : fold.test_end]
    frames = []
    for horizon in horizons:
        origins = targets - pd.Timedelta(days=horizon)
        point = model.predict_batch(sendout, outlook, origins, horizon)
        frames.append(pd.DataFrame({
            "model": model.name, "horizon_days": horizon, "fold": fold.fold_id, "target_date": targets,
            "actual": sendout.reindex(targets).to_numpy(), "point": point,
            "point_known_weather": model.predict_batch(sendout, hdd, origins, horizon),
            "lower_80": point * (1 - widths[horizon]), "upper_80": point * (1 + widths[horizon]),
            "relative_halfwidth_80": widths[horizon], "scale": scale,
        }))
    return frames


def _months_starting_in_test(folds: Sequence[Fold], sendout: pd.Series) -> list[pd.DatetimeIndex]:
    """The days of every whole month that starts inside the test windows, which follow one another."""
    targets = sendout.index[folds[0].test_start : folds[-1].test_end]
    months = []
    for start in targets[targets.is_month_start]:
        days = pd.date_range(start, start + pd.offsets.MonthEnd(0))
        if days[-1] <= sendout.index[-1]:
            months.append(days)
    return months


def _score_months(
    factory: ModelFactory, sendout: pd.Series, hdd: pd.Series, months: Sequence[pd.DatetimeIndex]
) -> pd.DataFrame:
    """Each month's total as forecast on its eve, by a model at most ``MONTHS_PER_REFIT`` months old."""
    rows = []
    for number, days in enumerate(months):
        eve = days[0] - pd.Timedelta(days=1)
        if number % MONTHS_PER_REFIT == 0:
            history = sendout[:eve]  # the eve is a month end, so all of this send-out is known
            model = factory().fit(history, hdd.reindex(history.index))
        outlook = known_weather(hdd[:eve], days[-1])
        rows.append({
            "model": model.name, "month": days[0], "actual": float(sendout[days].sum()),
            "point": float(predict_path(model, sendout, outlook, eve, len(days)).sum()),
        })
    return pd.DataFrame(rows)


def run_backtest(
    factories: Sequence[ModelFactory], sendout: pd.Series, hdd: pd.Series, *,
    horizons: Sequence[int] = HORIZONS, n_folds: int = N_FOLDS, test_days: int = TEST_DAYS,
    calibration_days: int = CALIBRATION_DAYS,
) -> BacktestResult:
    """``hdd`` is observed weather covering ``sendout``; the backtest hides what each origin could not know."""
    folds = generate_folds(
        len(sendout), n_folds, test_days // n_folds, purge_size=max(horizons), calibration_size=calibration_days
    )
    predictions, months = [], []
    for factory in factories:
        for fold in folds:
            train = sendout.iloc[: fold.fit_end + 1]
            model = factory().fit(train, hdd.reindex(train.index))
            # Models read weather only at target days, all of which follow the training slice.
            outlook = known_weather(hdd[: train.index[-1]], sendout.index[-1])
            predictions += _score_fold(model, fold, sendout, hdd, outlook, horizons)
        months.append(_score_months(factory, sendout, hdd, _months_starting_in_test(folds, sendout)))
    predictions = pd.concat(predictions, ignore_index=True)
    months = pd.concat(months, ignore_index=True)
    return BacktestResult(_summarise(predictions, months), predictions, months, folds)


def _mean_fold_mase(rows: pd.DataFrame, column: str) -> float:
    folds = rows.groupby("fold")
    return float(np.mean([
        mase(fold["actual"].to_numpy(), fold[column].to_numpy(), fold["scale"].iloc[0]) for _, fold in folds
    ]))


def _summarise(predictions: pd.DataFrame, months: pd.DataFrame) -> pd.DataFrame:
    """One row per model and horizon; the month-ahead scores are per model, so they repeat across horizons."""
    month_error = (months["point"] - months["actual"]) / months["actual"]
    month_ahead_mape = month_error.abs().groupby(months["model"]).mean()
    month_ahead_bias = month_error.groupby(months["model"]).mean()
    rows = []
    for (model, horizon), group in predictions.groupby(["model", "horizon_days"], sort=False):
        rows.append({
            "model": model, "horizon_days": horizon, "mase": _mean_fold_mase(group, "point"),
            "coverage_80": interval_coverage(
                group["actual"].to_numpy(), group["lower_80"].to_numpy(), group["upper_80"].to_numpy()
            ),
            "folds": group["fold"].nunique(),
            "mase_known_weather": _mean_fold_mase(group, "point_known_weather"),
            "month_ahead_mape": float(month_ahead_mape[model]),
            "month_ahead_bias": float(month_ahead_bias[model]),
        })
    return pd.DataFrame(rows)
