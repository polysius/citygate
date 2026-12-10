"""Classical RUL regressors that run on window features."""

from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LINEAR = "linear_regression"
GRADIENT_BOOSTING = "gradient_boosting"


def make_baselines(seed: int = 0) -> dict:
    return {
        LINEAR: make_pipeline(StandardScaler(), LinearRegression()),
        GRADIENT_BOOSTING: HistGradientBoostingRegressor(random_state=seed),
    }
