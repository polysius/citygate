"""What ``citygate demo`` prints about a run, over the small warehouse of two runs."""

import pytest
from rich.console import Console

from citygate.summary import print_run_summary
from tests.console.small_run import NEW, build_small_settings


@pytest.fixture
def printed(tmp_path) -> str:
    console = Console(record=True, width=200)
    print_run_summary(build_small_settings(tmp_path), NEW, console)
    return console.export_text()


def test_the_summary_prints_each_overhaul_with_its_window_usual_month_and_chosen_month(printed):
    assert "Turbine overhauls" in printed
    row = next(line for line in printed.splitlines() if "CS-B" in line and "2027-03" in line)
    cells = [cell.strip() for cell in row.split("│") if cell.strip()]
    assert cells == ["CS-B", "2027-01", "2027-03", "2027-03", "2027-02", "no"]


def test_the_derates_table_says_where_movable_overhauls_are_listed(printed):
    words = " ".join(printed.split())
    assert "movable overhauls are listed under Turbine overhauls" in words


def test_the_supply_plan_table_shows_what_flood_risk_adds_to_each_strategy(printed):
    assert "flood risk ($M)" in printed
    row = next(line for line in printed.splitlines() if line.strip().startswith("│ optimised"))
    cells = [cell.strip() for cell in row.split("│") if cell.strip()]
    assert cells[-1] == "0.50"  # the newer run's optimised plan: 0.25 $M x scale 2
