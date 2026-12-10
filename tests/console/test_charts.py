import io

import pandas as pd
from PIL import Image
from rich.console import Console

from citygate.console import charts, data, pngchart
from citygate.core.warehouse import Warehouse
from tests.console.small_run import NEW


def _view(small_settings):
    with Warehouse(small_settings.warehouse_path, read_only=True) as warehouse:
        return data.load_run(warehouse, NEW)


def _render(text) -> str:
    console = Console(file=io.StringIO(), width=120, color_system=None)
    console.print(text)
    return console.file.getvalue()


def test_plan_bars_draw_one_row_per_month_and_longer_bars_for_bigger_nominations(small_settings):
    rows = _render(charts.plan_bars(_view(small_settings).plan, width=30)).splitlines()
    months = [row for row in rows if row.startswith("2027")]
    assert len(months) == 3
    filled = [row.count("█") for row in months]
    assert filled[1] > filled[2] > filled[0]  # Feb 600, Mar 400, Jan 200
    assert "peaking" in months[1] and "peaking" not in months[0]


def test_forecast_chart_puts_one_dot_per_day_and_the_first_and_last_dates(small_settings):
    lines = _render(charts.forecast_chart(_view(small_settings).forecast, width=40, height=10)).splitlines()
    assert sum(line.count("●") for line in lines) == 5  # four days, plus the legend's dot
    assert "2027-01-01" in lines[10] and "2027-01-04" in lines[10]


def test_a_higher_forecast_day_sits_on_a_higher_row():
    points = pd.DataFrame(
        {
            "target_date": ["2027-01-01", "2027-01-02"],
            "point": [100.0, 200.0],
            "lower_80": [90.0, 190.0],
            "upper_80": [110.0, 210.0],
        }
    )
    lines = _render(charts.forecast_chart(points, width=10, height=8)).splitlines()
    dot_rows = [row for row, line in enumerate(lines[:8]) if "●" in line]
    assert dot_rows == [1, 6]  # the 200 day near the top (210 is row 0), the 100 day near the bottom (90 is row 7)


def test_empty_frames_draw_a_message_not_a_crash():
    assert "No supply plan" in charts.plan_bars(pd.DataFrame()).plain
    assert "No forecast" in charts.forecast_chart(pd.DataFrame()).plain


def test_png_charts_are_real_images(small_settings):
    view = _view(small_settings)
    for png in (pngchart.plan_png(view.plan), pngchart.forecast_png(view.forecast)):
        image = Image.open(io.BytesIO(png))
        assert image.format == "PNG" and image.width == pngchart.WIDTH
        assert len(image.getcolors(maxcolors=100_000)) > 3  # background, bars or band, text
