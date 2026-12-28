"""Write "Forecasting": the model scores, the champion and drift."""

from __future__ import annotations

import pandas as pd

from citygate.report.fmt import joined
from citygate.report.sections_drivers import DRIFT_LARGE, DRIFT_SMALL
from citygate.results.fmt import label_of, markdown_table
from citygate.results.readings import Tables

REPORTED_HORIZON_DAYS = 7


def _champion(tables: Tables) -> str:
    return str(tables["art_forecast_points"]["model"].iloc[0])


def _reported_horizon(backtest: pd.DataFrame) -> int:
    horizons = sorted(backtest["horizon_days"].unique())
    return REPORTED_HORIZON_DAYS if REPORTED_HORIZON_DAYS in horizons else int(horizons[0])


def _has_month_ahead_bias(backtest: pd.DataFrame) -> bool:
    """Runs made before the score existed lack the column, or hold nulls where the warehouse added it later."""
    return "month_ahead_bias" in backtest and bool(backtest["month_ahead_bias"].notna().all())


def forecast_table(tables: Tables) -> str:
    backtest = tables["art_forecast_backtest"]
    horizons = sorted(int(h) for h in backtest["horizon_days"].unique())
    shown = _reported_horizon(backtest)
    champion = _champion(tables)
    has_bias = _has_month_ahead_bias(backtest)
    rows = []
    for model in backtest["model"].unique():
        scores = backtest[backtest["model"] == model].set_index("horizon_days")
        label = label_of(model) + (" (champion)" if model == champion else "")
        row = [
            label,
            *[f"{scores.loc[horizon, 'mase']:.3f}" for horizon in horizons],
            f"{scores.loc[shown, 'coverage_80']:.3f}",
            f"{scores.loc[shown, 'mase_known_weather']:.3f}",
            f"{scores.loc[shown, 'month_ahead_mape']:.1%}",
        ]
        if has_bias:
            row.append(f"{scores.loc[shown, 'month_ahead_bias']:+.1%}")
        rows.append(row)
    header = [
        "Model",
        *[f"MASE, {horizon} day{'s' if horizon > 1 else ''}" for horizon in horizons],
        f"80% interval coverage, {shown} days",
        f"MASE given actual weather, {shown} days (diagnostic)",
        "Month-ahead error against EIA totals (MAPE)",
    ]
    if has_bias:
        header.append("Month-ahead bias")
    return markdown_table(header, rows)


def _month_ahead_bias_sentence(backtest: pd.DataFrame) -> str:
    """Which models forecast months too high or too low on average. Empty for a run without the score."""
    if not _has_month_ahead_bias(backtest):
        return ""
    biases = backtest.groupby("model", sort=False)["month_ahead_bias"].first()
    high = [f"{label_of(model)} (by {bias:.1%})" for model, bias in biases.items() if bias > 0]
    low = [f"{label_of(model)} (by {-bias:.1%})" for model, bias in biases.items() if bias < 0]
    directions = [f"{direction} for {joined(models)}" for direction, models in (("high", high), ("low", low)) if models]
    if not directions:
        return "No model's month-ahead forecasts run high or low on average."
    return f"On average the month-ahead forecasts run {', and '.join(directions)}."


def forecast_summary(tables: Tables) -> str:
    backtest = tables["art_forecast_backtest"]
    sentences = [_champion_sentence(tables), _month_ahead_bias_sentence(backtest), _drift_sentence(backtest)]
    return " ".join(sentence for sentence in sentences if sentence)


def _champion_sentence(tables: Tables) -> str:
    backtest = tables["art_forecast_backtest"]
    champion = _champion(tables)
    sentence = f"The champion is {label_of(champion)}."
    if champion == "seasonal_naive":
        return sentence
    mase = backtest.pivot(index="horizon_days", columns="model", values="mase")
    beaten = int((mase[champion] < mase["seasonal_naive"]).sum())
    if beaten == len(mase):
        return f"{sentence} Its MASE is below the seasonal naive forecast at every horizon."
    return f"{sentence} Its MASE is below the seasonal naive forecast at {beaten} of {len(mase)} horizons."


def _drift_sentence(backtest: pd.DataFrame) -> str:
    psi = float(backtest["drift_psi"].iloc[0])
    band = "small" if psi < DRIFT_SMALL else "moderate" if psi < DRIFT_LARGE else "large"
    return (
        "The population stability index of the latest complete heating season's degree days (October to April) "
        f"against earlier heating seasons is {psi:.2f}, which is {band} by the usual bands."
    )
