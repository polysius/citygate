"""Format the numbers, dates, names and tables that the page's sections print."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import pandas as pd

from citygate.model_value import TRUTH
from citygate.report.fmt import served_percent
from citygate.report.sections_plan import SERVICE_TARGET

MODEL_LABELS = {
    "seasonal_naive": "Seasonal naive",
    "hdd_regression": "HDD regression",
    "gbm_weather": "LightGBM, weather only",
    "gbm": "LightGBM, weather and lags",
    "linear_regression": "Linear regression",
    "gradient_boosting": "Gradient boosting",
    "handcrafted": "Handcrafted (default)",
    "raw_pixel": "Raw pixels (baseline)",
    "colour_histogram": "Colour histogram (baseline)",
    "popularity": "Popularity",
    "recent_popularity": "Recent popularity",
    "item_item_cf": "Item-item CF",
    "als": "ALS",
    "two_stage_ranker": "Two-stage ranker",
    TRUTH: "The truth",
}
NO_DIFFERENCE_MUSD = 0.05  # cost gaps that would print as $0.0M


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("|" + "".join(f" {cell} |" if cell else " |" for cell in line) for line in lines)


def month_name(value: date | pd.Timestamp) -> str:
    return pd.Timestamp(value).strftime("%B %Y")


def day_name(value: date | pd.Timestamp) -> str:
    stamp = pd.Timestamp(value)
    return f"{stamp.day} {stamp:%B %Y}"


def label_of(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def signed_musd(amount: float) -> str:
    return f"{'+' if amount >= 0 else '-'}${abs(amount):,.1f}M"


def above_or_below(change: float) -> str:
    return f"{abs(change):.1%} {'above' if change >= 0 else 'below'}"


def _percent_change(amount: float, base: float) -> str:
    return f"{abs(amount) / base:.1%}"


def is_tie(gap_musd: float) -> bool:
    return abs(gap_musd) < NO_DIFFERENCE_MUSD


def cheaper_than(gap_musd: float, base_musd: float | None = None) -> str:
    """'$X.XM (P%) less than', 'more than', or 'the same as' when the gap would print as $0.0M."""
    if is_tie(gap_musd):
        return "the same as"
    percent = f" ({_percent_change(gap_musd, base_musd)})" if base_musd is not None else ""
    return f"${abs(gap_musd):,.1f}M{percent} {'less' if gap_musd > 0 else 'more'} than"


def change_or_none(amount_musd: float) -> str:
    return "less than $0.1M" if is_tie(amount_musd) else signed_musd(amount_musd)


def served(fraction: float) -> str:
    """A served fraction, printed so that a narrow miss never reads as the service target."""
    return served_percent(fraction, SERVICE_TARGET)
