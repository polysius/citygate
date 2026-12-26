"""Nothing forecast at an origin may move when only the weather after that origin changes.

Daily send-out is a monthly total spread over its days by each day's share of the month's HDD, so
changing the weather late in a month re-deals the send-out of its earlier days. These tests change
the weather after an origin, rebuild send-out from it, and expect the same forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from citygate.forecast.backtest import run_backtest
from citygate.forecast.models import GradientBoosting, predict_path
from citygate.forecast.series import known_weather, sendout_by_sector, total_sendout
from citygate.forecast.train import MODEL_FACTORIES, forecast_with_intervals
from citygate.world import sendout as world_sendout
from tests.conftest import REAL_DIR

COLDER_F = 15.0
# Two folds are enough to cover both kinds of origin without the full backtest. Their length puts the
# newest fold's first origin, and so the end of its calibration span, in the middle of January.
FOLDS, TEST_DAYS = 2, 2 * 198
MID_MONTH_ORIGIN = pd.Timestamp("2026-01-19")
FIRST_ORIGIN_OF_A_FOLD = pd.Timestamp("2026-01-16")  # 30 days before the newest fold's first test day


class Rebuild:
    """Send-out and HDD rebuilt from the raw data with the weather after ``origin`` made colder.

    The sectors' weather-independent base loads are fitted over every month, which the forecast
    module cannot undo, so they are held at their honest values to isolate the monthly spread.
    """

    def __init__(self) -> None:
        self.gas = pd.read_csv(REAL_DIR / "ma_gas_monthly.csv", parse_dates=["month"])
        self.weather = pd.read_csv(REAL_DIR / "boston_daily_temps.csv", parse_dates=["date"])
        self.bases = []
        fit = world_sendout.base_load_in_hdd

        def record(*args):
            self.bases.append(fit(*args))
            return self.bases[-1]

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(world_sendout, "base_load_in_hdd", record)
            self.honest = self._series(self.weather)

    def _series(self, weather: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
        rows = world_sendout.disaggregate(self.gas, weather)
        hdd = world_sendout.weather_with_hdd(weather).set_index("date")["hdd65"].asfreq("D")
        return total_sendout(sendout_by_sector(rows)), hdd

    def colder_after(self, origin: pd.Timestamp) -> tuple[pd.Series, pd.Series]:
        weather = self.weather.copy()
        weather.loc[weather["date"] > origin, ["tmax_f", "tmin_f"]] -= COLDER_F
        bases = iter(self.bases)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(world_sendout, "base_load_in_hdd", lambda *args: next(bases))
            return self._series(weather)


@pytest.fixture(scope="module")
def rebuild() -> Rebuild:
    return Rebuild()


@pytest.fixture(scope="module")
def honest_backtest(rebuild):
    return run_backtest(list(MODEL_FACTORIES.values()), *rebuild.honest, n_folds=FOLDS, test_days=TEST_DAYS)


def test_the_rebuilt_series_differs_only_from_the_origins_month_onwards(rebuild):
    """The premise: colder days after the origin move send-out on days before it."""
    sendout, _ = rebuild.honest
    tampered, _ = rebuild.colder_after(MID_MONTH_ORIGIN)
    moved = sendout.index[~np.isclose(sendout, tampered)]
    assert moved.min() == pd.Timestamp("2026-01-01")


@pytest.mark.parametrize("name", MODEL_FACTORIES)
@pytest.mark.parametrize("origin", [MID_MONTH_ORIGIN, pd.Timestamp("2025-12-31")], ids=["mid_month", "month_end"])
def test_a_models_forecast_ignores_weather_after_its_origin(rebuild, name, origin):
    paths = []
    for sendout, hdd in (rebuild.honest, rebuild.colder_after(origin)):
        train = sendout[: origin - pd.Timedelta(days=90)]
        model = MODEL_FACTORIES[name]().fit(train, hdd.reindex(train.index))
        outlook = known_weather(hdd[:origin], origin + pd.Timedelta(days=30))
        paths.append(predict_path(model, sendout, outlook, origin, 30))
    np.testing.assert_allclose(*paths)


@pytest.mark.parametrize("step", [1, 7, 30])
def test_the_gbm_features_at_an_origin_ignore_weather_after_it(rebuild, step):
    """A tree can ignore a changed feature by luck, so the features are compared themselves."""
    origins = pd.date_range("2025-11-25", MID_MONTH_ORIGIN)
    features = []
    for sendout, hdd in (rebuild.honest, rebuild.colder_after(MID_MONTH_ORIGIN)):
        outlook = known_weather(hdd[:MID_MONTH_ORIGIN], MID_MONTH_ORIGIN + pd.Timedelta(days=step))
        features.append(GradientBoosting()._build(sendout, outlook, origins, step))
    pd.testing.assert_frame_equal(*features)


@pytest.mark.parametrize("origin", [MID_MONTH_ORIGIN, FIRST_ORIGIN_OF_A_FOLD], ids=["mid_month", "first_of_fold"])
def test_the_backtest_up_to_an_origin_ignores_weather_after_it(rebuild, honest_backtest, origin):
    tampered = run_backtest(
        list(MODEL_FACTORIES.values()), *rebuild.colder_after(origin), n_folds=FOLDS, test_days=TEST_DAYS
    )

    def made_by_then(result):
        rows = result.predictions
        lead = pd.to_timedelta(rows["horizon_days"], unit="D")
        columns = ["model", "horizon_days", "target_date", "point", "lower_80", "upper_80"]
        return rows[rows["target_date"] - lead <= origin][columns].reset_index(drop=True)

    assert len(made_by_then(honest_backtest))
    newest = honest_backtest.folds[-1]
    first_test_day = rebuild.honest[0].index[newest.test_start]
    assert first_test_day - pd.Timedelta(days=30) == FIRST_ORIGIN_OF_A_FOLD
    pd.testing.assert_frame_equal(made_by_then(honest_backtest), made_by_then(tampered))


@pytest.mark.parametrize("name", MODEL_FACTORIES)
def test_the_production_forecast_ignores_weather_after_its_origin(rebuild, name):
    origin = pd.Timestamp("2025-12-31")
    points = [
        forecast_with_intervals(MODEL_FACTORIES[name], sendout[:origin], hdd)
        for sendout, hdd in (rebuild.honest, rebuild.colder_after(origin))
    ]
    pd.testing.assert_frame_equal(*points)


def test_a_production_forecast_from_inside_a_month_is_refused(rebuild):
    """Send-out cut off mid-month was spread using the rest of that month's weather."""
    sendout, hdd = rebuild.honest
    with pytest.raises(ValueError, match="month end"):
        forecast_with_intervals(MODEL_FACTORIES["seasonal_naive"], sendout[:MID_MONTH_ORIGIN], hdd)
