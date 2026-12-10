"""The same two charts as ``charts``, drawn as PNG with Pillow for terminals that show images."""

from __future__ import annotations

import io

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from citygate.console import theme

SUPERSAMPLE = 2  # draw at 2x and shrink, which smooths the polygon edges Pillow draws without antialiasing
WIDTH, MARGIN_LEFT, MARGIN_RIGHT, MARGIN_TOP, MARGIN_BOTTOM = 960, 90, 40, 60, 50
PLAN_LABEL_ROOM = 70  # right of the bars, for the nomination figure
FORECAST_HEIGHT = 420
BAR_HEIGHT, BAR_GAP = 22, 12


class _Canvas:
    """A background-coloured image that is drawn in 1x coordinates and saved shrunk back to 1x."""

    def __init__(self, width: int, height: int) -> None:
        self.size = (width, height)
        self.image = Image.new("RGB", (width * SUPERSAMPLE, height * SUPERSAMPLE), theme.BACKGROUND)
        self.draw = ImageDraw.Draw(self.image)
        self._fonts: dict[int, ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}

    def font(self, size: int):
        if size not in self._fonts:
            self._fonts[size] = ImageFont.load_default(size * SUPERSAMPLE)
        return self._fonts[size]

    def scaled(self, coordinates: list[float]) -> list[float]:
        return [value * SUPERSAMPLE for value in coordinates]

    def rectangle(self, box: list[float], fill: str) -> None:
        self.draw.rectangle(self.scaled(box), fill=fill)

    def polygon(self, points: list[tuple[float, float]], fill: str) -> None:
        self.draw.polygon([(x * SUPERSAMPLE, y * SUPERSAMPLE) for x, y in points], fill=fill)

    def line(self, points: list[tuple[float, float]], fill: str, width: float) -> None:
        self.draw.line(
            [(x * SUPERSAMPLE, y * SUPERSAMPLE) for x, y in points], fill=fill, width=round(width * SUPERSAMPLE)
        )

    def text(self, xy: tuple[float, float], content: str, fill: str, size: int = 14, anchor: str = "la") -> None:
        self.draw.text(
            (xy[0] * SUPERSAMPLE, xy[1] * SUPERSAMPLE), content, fill=fill, font=self.font(size), anchor=anchor
        )

    def png(self) -> bytes:
        buffer = io.BytesIO()
        self.image.resize(self.size, Image.Resampling.LANCZOS).save(buffer, "PNG")
        return buffer.getvalue()


def plan_png(plan: pd.DataFrame) -> bytes:
    """Monthly nominations as horizontal bars against pipeline and peaking capacity."""
    rows = len(plan)
    canvas = _Canvas(WIDTH, MARGIN_TOP + rows * (BAR_HEIGHT + BAR_GAP) + MARGIN_BOTTOM)
    canvas.text((MARGIN_LEFT, 20), "Monthly nomination against capacity (MMcf)", theme.FOREGROUND, size=18)
    scale = float((plan["pipeline_cap_mmcf"] + plan["peaking_cap_mmcf"]).combine(plan["nomination_mmcf"], max).max())
    bar_width = WIDTH - MARGIN_LEFT - MARGIN_RIGHT - PLAN_LABEL_ROOM

    def x_of(value: float) -> float:
        return MARGIN_LEFT + value / scale * bar_width

    for index, row in enumerate(plan.itertuples()):
        top = MARGIN_TOP + index * (BAR_HEIGHT + BAR_GAP)
        bottom = top + BAR_HEIGHT
        canvas.text((MARGIN_LEFT - 10, top + BAR_HEIGHT / 2), str(row.month)[:7], theme.MUTED, anchor="rm")
        total_capacity = row.pipeline_cap_mmcf + row.peaking_cap_mmcf
        canvas.rectangle([MARGIN_LEFT, top, x_of(total_capacity), bottom], theme.SURFACE)
        canvas.rectangle([x_of(row.pipeline_cap_mmcf), top, x_of(total_capacity), bottom], "#4a3a1c")
        canvas.rectangle(
            [MARGIN_LEFT, top, x_of(row.nomination_mmcf), bottom], theme.AMBER if row.peaking_active else theme.FLAME
        )
        canvas.line(
            [(x_of(row.pipeline_cap_mmcf), top - 3), (x_of(row.pipeline_cap_mmcf), bottom + 3)], theme.FOREGROUND, 1.5
        )
        canvas.text(
            (x_of(max(row.nomination_mmcf, total_capacity)) + 8, top + BAR_HEIGHT / 2),
            f"{row.nomination_mmcf:,.0f}",
            theme.FOREGROUND,
            size=13,
            anchor="lm",
        )
    legend_y = MARGIN_TOP + rows * (BAR_HEIGHT + BAR_GAP) + 10
    canvas.text(
        (MARGIN_LEFT, legend_y),
        "blue: nominated   amber: nominated while peaking   white tick: pipeline cap   brown: peaking room",
        theme.MUTED,
        size=13,
    )
    return canvas.png()


def forecast_png(points: pd.DataFrame) -> bytes:
    """The forecast line over its 80% band."""
    canvas = _Canvas(WIDTH, FORECAST_HEIGHT)
    canvas.text((MARGIN_LEFT, 20), "Send-out forecast with 80% interval", theme.FOREGROUND, size=18)
    plot_width = WIDTH - MARGIN_LEFT - MARGIN_RIGHT
    plot_height = FORECAST_HEIGHT - MARGIN_TOP - MARGIN_BOTTOM
    low, high = float(points["lower_80"].min()), float(points["upper_80"].max())
    span = (high - low) or 1.0
    days = len(points)

    def x_of(day: int) -> float:
        return MARGIN_LEFT + (day / max(days - 1, 1)) * plot_width

    def y_of(value: float) -> float:
        return MARGIN_TOP + (high - value) / span * plot_height

    for tick in range(5):
        value = low + span * tick / 4
        canvas.line([(MARGIN_LEFT, y_of(value)), (WIDTH - MARGIN_RIGHT, y_of(value))], theme.SURFACE, 1)
        canvas.text((MARGIN_LEFT - 10, y_of(value)), f"{value:,.0f}", theme.MUTED, size=13, anchor="rm")

    upper = [(x_of(day), y_of(value)) for day, value in enumerate(points["upper_80"])]
    lower = [(x_of(day), y_of(value)) for day, value in enumerate(points["lower_80"])]
    canvas.polygon(upper + lower[::-1], theme.BAND)
    canvas.line([(x_of(day), y_of(value)) for day, value in enumerate(points["point"])], theme.FLAME, 2.5)

    axis_y = FORECAST_HEIGHT - MARGIN_BOTTOM + 14
    canvas.text((MARGIN_LEFT, axis_y), str(points["target_date"].iloc[0])[:10], theme.MUTED, size=13)
    canvas.text(
        (WIDTH - MARGIN_RIGHT, axis_y), str(points["target_date"].iloc[-1])[:10], theme.MUTED, size=13, anchor="ra"
    )
    return canvas.png()
