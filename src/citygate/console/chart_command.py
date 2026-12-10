"""``citygate chart plan|forecast``: an inline image where the terminal can show one, else a Unicode chart."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from rich.console import Console

from citygate.console import charts, data, kitty, pngchart
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse


def show_chart(settings: Settings, chart: str, console: Console, *, png_path: Path | None = None) -> int:
    if not settings.warehouse_path.exists():
        console.print("[red]No warehouse yet: run `citygate demo` first.[/red]")
        return 1
    with Warehouse(settings.warehouse_path, read_only=True) as warehouse:
        run_id = data.resolve_run_id(warehouse, None)
        if run_id is None:
            console.print("[red]No successful run yet: run `citygate demo` first.[/red]")
            return 1
        frame = data.plan_by_month(warehouse, run_id) if chart == "plan" else data.forecast_points(warehouse, run_id)
    if frame.empty:
        console.print(f"[red]Run {run_id} has no {chart} to draw.[/red]")
        return 1

    if png_path is not None or (sys.stdout.isatty() and kitty.supports_graphics(os.environ)):
        png = pngchart.plan_png(frame) if chart == "plan" else pngchart.forecast_png(frame)
        if png_path is not None:
            png_path.write_bytes(png)
            console.print(f"wrote {png_path}")
        else:
            kitty.show_png(png)
    else:
        console.print(charts.plan_bars(frame) if chart == "plan" else charts.forecast_chart(frame))
    return 0
