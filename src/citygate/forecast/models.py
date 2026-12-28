"""Forecasters of daily send-out, all behind one protocol.

The weather series a forecaster is given says what was known at the origin about each target day:
in a forecast or a backtest, the day-of-year normal; in a demand scenario or the known-weather
diagnostic, the temperature itself. Forecasters read it only at target days, and read send-out only
up to the last month end on or before the origin (``series.sendout_known_through``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Protocol, runtime_checkable

import lightgbm as lgb
import numpy as np
import pandas as pd

from citygate.forecast.series import calendar_features, sendout_known_through

SEASONAL_PERIOD_DAYS = 7
# Training windows (years of recent history) the weather models choose from by validation.
WINDOW_CANDIDATES_YEARS = (3, 5, 8, 15)
VALIDATION_DAYS = 365
# Step sizes the GBM trains on; its ``step`` feature interpolates between them at predict time.
GBM_TRAINING_STEPS = (1, 3, 7, 14, 30)


@runtime_checkable
class Forecaster(Protocol):
    """Predicts send-out ``step`` days after each origin.

    ``fit`` gets the training slice of send-out and the weather over the same days. ``predict_batch``
    gets the full observed series, the weather series and many origins; it reads send-out only through
    the last month end on or before each origin, and weather only at each target day. ``predict_path``
    is the same forecast for each of the ``horizon`` days after one origin, made in one pass because
    building the features day by day is slow.
    """

    name: str

    def fit(self, sendout: pd.Series, hdd: pd.Series) -> Forecaster: ...

    def predict_batch(
        self, sendout: pd.Series, hdd: pd.Series, origins: pd.DatetimeIndex, step: int
    ) -> np.ndarray: ...

    def predict_path(self, sendout: pd.Series, hdd: pd.Series, origin: pd.Timestamp, horizon: int) -> np.ndarray: ...


def _targets(origins: pd.DatetimeIndex, step: int | np.ndarray) -> pd.DatetimeIndex:
    """The day ``step`` days after each origin. ``step`` is one number for all origins, or one each."""
    return origins + pd.to_timedelta(step, unit="D")


def _path_origins_and_steps(origin: pd.Timestamp, horizon: int) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """One origin repeated beside steps 1 to ``horizon``, the batch that forecasts a whole path."""
    return pd.DatetimeIndex([origin] * horizon), np.arange(1, horizon + 1)


class SeasonalNaive:
    """Repeats the most recent same weekday: the baseline every other model must beat."""

    name = "seasonal_naive"

    def fit(self, sendout: pd.Series, hdd: pd.Series) -> SeasonalNaive:
        return self

    def predict_batch(self, sendout, hdd, origins, step):
        targets = _targets(origins, step)
        days_ahead = (targets - sendout_known_through(origins)).days.to_numpy()
        weeks_back = -(-days_ahead // SEASONAL_PERIOD_DAYS)  # ceil: the latest same weekday already known
        source = targets - pd.to_timedelta(SEASONAL_PERIOD_DAYS * weeks_back, unit="D")
        return sendout.reindex(source).to_numpy(float)

    def predict_path(self, sendout, hdd, origin, horizon):
        return self.predict_batch(sendout, hdd, *_path_origins_and_steps(origin, horizon))


def _recent(index: pd.DatetimeIndex, window_years: int | None) -> np.ndarray:
    """Boolean mask of the days within ``window_years`` of the last day (all days for ``None``)."""
    if window_years is None:
        return np.ones(len(index), dtype=bool)
    return np.asarray(index > index[-1] - pd.DateOffset(years=window_years))


def choose_window(
    fit_with_window: Callable[[int | None, pd.Series, pd.Series], WeatherDriven],
    sendout: pd.Series, hdd: pd.Series, windows: Sequence[int | None],
) -> int | None:
    """The training window (years) whose model best predicts the last year of ``sendout``.

    Ported from forecast-to-decision's ``choose_spec``. Annual demand moves in steps (rate cases,
    conservation, the 2013 gas conversions), so older years can bias the level; a recent window
    trades some data for a level that matches current demand. The choice sees only ``sendout``.
    """
    if len(windows) == 1:
        return windows[0]
    train, validation = sendout.iloc[:-VALIDATION_DAYS], sendout.iloc[-VALIDATION_DAYS:]
    errors = {}
    for window in windows:
        model = fit_with_window(window, train, hdd)
        errors[window] = float(np.mean(np.abs(validation.to_numpy() - model.predict_weather(validation.index, hdd))))
    return min(errors, key=errors.get)


class WeatherDriven(Protocol):
    """A forecaster that prices any weather without send-out history, as demand scenarios need."""

    def predict_weather(self, dates: pd.DatetimeIndex, hdd: pd.Series) -> np.ndarray: ...


class HddRegression:
    """Daily OLS of send-out on heating degree days, day of week, month and a trend.

    Ported in spirit from forecast-to-decision's monthly model. Days in month and the billing-lag
    term become day of week and month effects at daily grain. The HDD slope is fitted per month,
    since shoulder months switch heating on gradually and winter months carry the full load.
    ``windows`` are the training windows in years to choose from by validation (``None`` is all
    history); one window skips the choice.
    """

    name = "hdd_regression"

    def __init__(self, windows: Sequence[int | None] = WINDOW_CANDIDATES_YEARS) -> None:
        self.windows = tuple(windows)
        self.window_years: int | None = None
        self._coefficients: np.ndarray | None = None

    @staticmethod
    def design(dates: pd.DatetimeIndex, hdd: pd.Series) -> np.ndarray:
        calendar = calendar_features(dates)
        today = hdd.reindex(dates).to_numpy(float)
        # Compared as arrays: a backtest builds this matrix over a thousand times, and comparing Series is slow.
        month, day_of_week = calendar["month"].to_numpy(), calendar["dow"].to_numpy()
        months = [(month == m).astype(float) for m in range(1, 13)]
        columns = [np.ones(len(dates)), calendar["trend_years"].to_numpy()]
        columns += [(day_of_week == d).astype(float) for d in range(1, 7)]
        columns += months[1:]  # January is the reference month
        columns += [today * in_month for in_month in months]
        return np.column_stack(columns)

    def _fit_window(self, window: int | None, sendout: pd.Series, hdd: pd.Series) -> HddRegression:
        recent = _recent(sendout.index, window)
        dates = sendout.index[recent]
        self._coefficients, *_ = np.linalg.lstsq(self.design(dates, hdd), sendout.to_numpy(float)[recent], rcond=None)
        return self

    def fit(self, sendout: pd.Series, hdd: pd.Series) -> HddRegression:
        self.window_years = choose_window(
            lambda window, train, weather: HddRegression((window,))._fit_window(window, train, weather),
            sendout, hdd, self.windows,
        )
        return self._fit_window(self.window_years, sendout, hdd)

    def predict_weather(self, dates: pd.DatetimeIndex, hdd: pd.Series) -> np.ndarray:
        """Send-out on ``dates`` given the weather. No send-out history is needed."""
        return self.design(dates, hdd) @ self._coefficients

    def predict_batch(self, sendout, hdd, origins, step):
        return self.predict_weather(_targets(origins, step), hdd)

    def predict_path(self, sendout, hdd, origin, horizon):
        rows = self.design(_targets(*_path_origins_and_steps(origin, horizon)), hdd)
        # One product per day. A single matrix-vector product sums in another order and moves the last digits.
        return (rows[:, None, :] @ self._coefficients)[:, 0]


class GradientBoosting:
    """LightGBM on calendar, weather and (optionally) recent send-out level.

    With ``use_history`` it is a direct multi-step forecaster: the latest, 7 day and 28 day mean of the
    send-out known at the origin are features, plus the days from there to the target. Without it the
    model sees only calendar and weather, so it can price any weather, which is what demand scenarios
    need (and it chooses its training window like ``HddRegression``). HDD is constrained to raise
    demand, so a colder day never forecasts less than a milder one.
    """

    def __init__(self, *, use_history: bool = True, windows: Sequence[int | None] | None = None, seed: int = 0) -> None:
        self.name = "gbm" if use_history else "gbm_weather"
        self.use_history = use_history
        self.windows = tuple(windows) if windows is not None else ((None,) if use_history else WINDOW_CANDIDATES_YEARS)
        self.window_years: int | None = None
        self.seed = seed
        self._model: lgb.LGBMRegressor | None = None

    @staticmethod
    def _features(targets: pd.DatetimeIndex, hdd: pd.Series) -> pd.DataFrame:
        features = calendar_features(targets)[["dow", "month", "season_sin", "season_cos", "trend_years"]]
        features["hdd"] = hdd.reindex(targets).to_numpy(float)
        return features.reset_index(drop=True)

    @staticmethod
    def _history_features(sendout: pd.Series, origins: pd.DatetimeIndex, step: int | np.ndarray) -> pd.DataFrame:
        trailing = {
            "last": sendout,
            "mean_7": sendout.rolling(7, min_periods=1).mean(),
            "mean_28": sendout.rolling(28, min_periods=1).mean(),
        }
        known = sendout_known_through(origins)
        rows = {name: values.reindex(known).to_numpy(float) for name, values in trailing.items()}
        targets = _targets(origins, step)
        rows["days_since_known"] = (targets - known).days.to_numpy(float)
        return pd.DataFrame(rows)

    def _build(
        self, sendout: pd.Series, hdd: pd.Series, origins: pd.DatetimeIndex, step: int | np.ndarray
    ) -> pd.DataFrame:
        features = self._features(_targets(origins, step), hdd)
        if self.use_history:
            features = pd.concat([features, self._history_features(sendout, origins, step)], axis=1)
        return features

    def _fit_window(self, window: int | None, sendout: pd.Series, hdd: pd.Series) -> GradientBoosting:
        recent = sendout.index[_recent(sendout.index, window)]
        parts, targets = [], []
        for step in GBM_TRAINING_STEPS if self.use_history else (0,):
            # A training row is a target day whose origin (target - step) is still inside the slice.
            origins = recent[recent - pd.Timedelta(days=step) >= sendout.index[0]] - pd.Timedelta(days=step)
            parts.append(self._build(sendout, hdd, origins, step))
            targets.append(sendout.reindex(origins + pd.Timedelta(days=step)).to_numpy(float))
        x, y = pd.concat(parts, ignore_index=True), np.concatenate(targets)
        keep = x.notna().all(axis=1).to_numpy() & np.isfinite(y)
        x, y = x[keep], y[keep]
        self._model = lgb.LGBMRegressor(
            n_estimators=200, learning_rate=0.08, num_leaves=31, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
            monotone_constraints=[1 if column == "hdd" else 0 for column in x.columns],
            random_state=self.seed, deterministic=True, force_row_wise=True, n_jobs=1, verbose=-1,
        )
        self._model.fit(x, y)
        return self

    def fit(self, sendout: pd.Series, hdd: pd.Series) -> GradientBoosting:
        def fitted(window: int | None, train: pd.Series, weather: pd.Series) -> GradientBoosting:
            single = GradientBoosting(use_history=False, windows=(window,), seed=self.seed)
            return single._fit_window(window, train, weather)

        self.window_years = choose_window(fitted, sendout, hdd, self.windows) if not self.use_history else None
        return self._fit_window(self.window_years, sendout, hdd)

    def predict_weather(self, dates: pd.DatetimeIndex, hdd: pd.Series) -> np.ndarray:
        if self.use_history:
            raise TypeError("a gbm with history needs an origin; use predict_batch")
        return self._model.predict(self._features(dates, hdd))

    def predict_batch(self, sendout, hdd, origins, step):
        return self._model.predict(self._build(sendout, hdd, origins, step))

    def predict_path(self, sendout, hdd, origin, horizon):
        return self.predict_batch(sendout, hdd, *_path_origins_and_steps(origin, horizon))
