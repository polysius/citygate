"""Unicode charts for the terminal: the plan against capacity and the forecast with its 80% band.

These are the fallback for terminals that cannot draw images, and the charts the console shows. They
take frames from ``console.data`` and return Rich ``Text``.
"""

from __future__ import annotations

import pandas as pd
from rich.style import Style
from rich.text import Text

from citygate.console import theme

PLAN_LEGEND = "█ nominated   ░ pipeline room left   ▒ peaking room   amber: peaking in use"


def plan_bars(plan: pd.DataFrame, width: int = 40) -> Text:
    """One horizontal bar per plan month: the nomination against pipeline and peaking capacity."""
    if plan.empty:
        return Text("No supply plan in this run.", style=theme.MUTED)
    scale = float((plan["pipeline_cap_mmcf"] + plan["peaking_cap_mmcf"]).combine(plan["nomination_mmcf"], max).max())
    text = Text()
    for row in plan.itertuples():
        nominated = round(row.nomination_mmcf / scale * width)
        pipeline = round(row.pipeline_cap_mmcf / scale * width)
        total = round((row.pipeline_cap_mmcf + row.peaking_cap_mmcf) / scale * width)
        text.append(f"{str(row.month)[:7]}  ", style=theme.MUTED)
        for cell in range(width):
            if cell < nominated:
                text.append("█", style=theme.AMBER if row.peaking_active and cell >= pipeline else theme.FLAME)
            elif cell < pipeline:
                text.append("░", style=theme.MUTED)
            elif cell < total:
                text.append("▒", style=theme.AMBER)
            else:
                text.append(" ")
        text.append(f"  {row.nomination_mmcf:>9,.0f} of {row.pipeline_cap_mmcf:>9,.0f} MMcf")
        text.append("  peaking\n" if row.peaking_active else "\n", style=theme.AMBER)
    text.append(PLAN_LEGEND, style=theme.MUTED)
    return text


def forecast_chart(points: pd.DataFrame, width: int = 60, height: int = 14) -> Text:
    """The forecast as a line of dots over its 80% band, one or more columns per day."""
    if points.empty:
        return Text("No forecast in this run.", style=theme.MUTED)
    days = len(points)
    columns_per_day = max(1, width // days)
    low, high = float(points["lower_80"].min()), float(points["upper_80"].max())
    span = (high - low) or 1.0

    def row_of(value: float) -> int:
        """Row 0 is the top of the chart."""
        return round((high - value) / span * (height - 1))

    band = Style(bgcolor=theme.BAND)
    grid = [[(" ", Style()) for _ in range(days * columns_per_day)] for _ in range(height)]
    for day, point in enumerate(points.itertuples()):
        top, bottom, dot = row_of(point.upper_80), row_of(point.lower_80), row_of(point.point)
        for column in range(day * columns_per_day, (day + 1) * columns_per_day):
            for row in range(top, bottom + 1):
                grid[row][column] = (" ", band)
        centre = day * columns_per_day + columns_per_day // 2
        grid[dot][centre] = ("●", Style(color=theme.FLAME, bgcolor=theme.BAND))

    text = Text()
    for row, cells in enumerate(grid):
        label = f"{high - span * row / (height - 1):>9,.0f} " if row in (0, height // 2, height - 1) else " " * 10
        text.append(label, style=theme.MUTED)
        for character, style in cells:
            text.append(character, style=style)
        text.append("\n")
    first, last = str(points["target_date"].iloc[0])[:10], str(points["target_date"].iloc[-1])[:10]
    gap = max(1, days * columns_per_day - len(first) - len(last))
    text.append(" " * 10 + first + " " * gap + last + "\n", style=theme.MUTED)
    text.append(" " * 10 + "● forecast   shaded: 80% interval   daily send-out", style=theme.MUTED)
    return text
