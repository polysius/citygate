"""Daily send-out forecasting and the monthly demand scenarios the supply plan buys against.

Ported from lstm-load-forecasting (forecaster protocol, rolling-origin backtest, MASE, conformal
intervals, PSI drift, champion gate) and forecast-to-decision (HDD regression, weather-year scenarios).
"""

from citygate.forecast.nodes import register

__all__ = ["register"]
