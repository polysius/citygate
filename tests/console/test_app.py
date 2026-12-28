"""Open each console tab with Textual's pilot over the small warehouse."""

import asyncio
import functools

import pytest
from textual.widgets import DataTable, Input, OptionList, RichLog, Static, TabbedContent

from citygate.console.app import CitygateConsole
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from tests.console.small_run import (
    NEW,
    OLD,
    add_plan_changes,
    move_to_another_graph,
    set_weather_trend,
    set_weather_year_count,
)

SIZE = (150, 60)


def pilot_test(test):
    """Run an async test body to completion; the project has no async pytest plugin."""

    @functools.wraps(test)
    def run(**fixtures):
        asyncio.run(test(**fixtures))

    return run


def _text(app, selector: str) -> str:
    return str(app.query_one(selector, Static).content)


def _cells(app, selector: str) -> list[list[str]]:
    table = app.query_one(selector, DataTable)
    return [[str(cell) for cell in table.get_row_at(row)] for row in range(table.row_count)]


@pilot_test
async def test_plan_tab_shows_strategies_bars_derates_overhauls_and_reduction(small_settings):
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        assert app.sub_title == f"run {NEW}"
        assert _cells(app, "#strategies")[0][:2] == ["optimised", "20.0"]
        bars = _text(app, "#plan-bars")
        assert "2027-02" in bars and "peaking" in bars
        assert ["CS-B", "pipeline", "overhaul", "0.50"] in _cells(app, "#derates")
        assert _cells(app, "#maintenance") == [["CS-B", "2027-01", "2027-03", "2027-03", "2027-02", "no"]]
        assert "2027-02" in _text(app, "#reduction")  # the peaking month
        assert "12 MMcf" in _text(app, "#reduction")


@pilot_test
async def test_plan_tab_shows_the_surge_states_and_the_flood_risk_premium(small_settings):
    app = CitygateConsole(small_settings)
    async with app.run_test(size=(140, 50)):
        assert _cells(app, "#strategies")[0][3] == "0.50"
        assert _cells(app, "#surge-states") == [
            ["0", "90.0%", "0%", "0%", "0%", "18.0", "100.0%", "100.0%"],
            ["3", "10.0%", "0%", "60%", "0%", "30.0", "98.0%", "97.0%"],
        ]
        premium = str(app.query_one("#flood-premium", Static).render())
        assert "Flood risk adds $0.50M to the optimised plan's expected cost" in premium


@pilot_test
async def test_plan_tab_shows_each_worst_case_beside_the_capacity_ceiling(small_settings):
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        assert [row[4:] for row in _cells(app, "#strategies")] == [
            ["97.0%", "97.0%", "yes"],
            ["95.0%", "97.0%", "no"],
        ]
        note = _text(app, "#capacity-ceiling")
        assert "No commitment could serve more than 97.0%" in note
        assert "needs 2 MMcf more gas" in note
        assert "pipeline and peaking are all at their limits, and more of any of them would serve more" in note


@pilot_test
async def test_plan_tab_shows_what_protecting_each_flooded_site_is_worth(small_settings):
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        assert _cells(app, "#site-protection") == [
            ["LNG-A", "peaking", "0.40", "98.8%", "yes"],
            ["LNG-B", "peaking", "0.10", "97.9996%", "no"],  # a narrow miss never prints as the target
            ["every site", "", "1.00", "99.0%", "yes"],
        ]
        assert "understates what protection is worth" in _text(app, "#protection-note")


@pilot_test
async def test_plan_tab_says_which_protection_meets_the_target_capacity_rules_out(small_settings):
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        ruled_out = "no, contracted capacity rules it out"
        assert _cells(app, "#service-target") == [
            ["none", ruled_out, "97.0%", "", "", ""],
            ["LNG-A", "yes", "98.8%", "19.60", "-0.40", "98.8%"],
            ["LNG-B", ruled_out, "97.9996%", "", "", ""],
            ["every site", "yes", "99.0%", "19.00", "-1.00", "99.0%"],
        ]
        note = _text(app, "#service-target-note")
        assert "Today's contracted capacity rules out R2" in note
        assert (
            "protecting LNG-A meets it, and that plan is expected to cost $0.40M a year less than the optimised "
            "plan, not counting the cost of the protection."
        ) in note


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (
            "UPDATE art_service_target SET status = 'met', added_cost_musd = 0.3 WHERE asset_id = 'no site'",
            "can be met within today's contracts with nothing protected, and the cheapest plan that does is expected "
            "to cost $0.30M a year more than the optimised plan.",
        ),
        (
            "UPDATE art_service_target SET status = 'infeasible' WHERE asset_id IN ('no site', 'LNG-A')",
            "protecting every flooded site at once meets it",
        ),
        ("UPDATE art_service_target SET status = 'ceiling_short'", "no protection studied meets it"),
        ("DELETE FROM art_service_target WHERE asset_id LIKE 'LNG%'", "there is none to protect"),
        (
            "UPDATE art_service_target SET status = 'solver could not tell' WHERE asset_id = 'no site'",
            "does not show whether R2",
        ),
        (
            "UPDATE art_service_target SET status = 'solver could not tell' WHERE asset_id <> 'no site'",
            "no protection studied is shown to meet it",
        ),
    ],
)
@pilot_test
async def test_plan_tab_words_each_outcome_of_the_service_target(small_settings, change, expected):
    with Warehouse(small_settings.warehouse_path) as warehouse:
        warehouse.execute(change)
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        assert expected in _text(app, "#service-target-note")


@pilot_test
async def test_plan_tab_adds_the_30_year_figures_only_for_a_run_on_another_window(small_settings):
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        assert len(app.query_one("#strategies", DataTable).columns) == 7
        assert not app.query_one("#reference-note").display

    set_weather_year_count(small_settings, NEW, 15)
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        assert [row[7:] for row in _cells(app, "#strategies")] == [["21.0", "96.0%"], ["25.0", "94.0%"]]
        assert "latest 15 weather years" in _text(app, "#reference-note")


@pilot_test
async def test_plan_tab_compares_the_plan_with_an_average_winter_and_foresight(small_settings):
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        assert app.query_one("#weather-information").display
        assert _cells(app, "#weather-plans") == [
            ["Optimised plan", "20.0", "97.0%", "2027-02", "CS-B 2027-02"],
            ["Plan for an average winter", "21.5", "95.0%", "none", "CS-B 2027-03"],
            ["Perfect weather foresight", "19.0", "", "", ""],
        ]


@pilot_test
async def test_plan_tab_hides_the_weather_comparison_for_a_run_without_it(small_settings):
    app = CitygateConsole(small_settings, run_id=OLD)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause()
        assert not app.query_one("#weather-information").display


@pilot_test
async def test_plan_tab_adds_the_30_year_figures_for_a_run_on_trended_weather_years(small_settings):
    set_weather_trend(small_settings, NEW)
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        assert [row[7:] for row in _cells(app, "#strategies")] == [["21.0", "96.0%"], ["25.0", "94.0%"]]
        assert "moved along the warming trend" in _text(app, "#reference-note")


@pilot_test
async def test_an_older_run_on_another_window_shows_blank_30_year_figures(small_settings):
    set_weather_year_count(small_settings, OLD, 15)
    app = CitygateConsole(small_settings, run_id=OLD)
    async with app.run_test(size=SIZE):
        assert [row[7:] for row in _cells(app, "#strategies")] == [["", ""], ["", ""]]


@pilot_test
async def test_a_run_from_before_these_findings_shows_them_as_missing(small_settings):
    app = CitygateConsole(small_settings, run_id=OLD)
    async with app.run_test(size=SIZE):
        assert [row[4:] for row in _cells(app, "#strategies")] == [["", "", ""], ["", "", ""]]
        assert "did not store capacity ceilings" in _text(app, "#capacity-ceiling")
        assert [row[7] for row in _cells(app, "#surge-states")] == ["", ""]
        assert _cells(app, "#month-ahead") == []
        assert _cells(app, "#site-protection") == []
        assert "did not value site protection" in _text(app, "#protection-note")
        assert _cells(app, "#service-target") == []
        assert "did not price the service target" in _text(app, "#service-target-note")


@pilot_test
async def test_an_expected_served_fraction_just_short_of_the_target_never_prints_as_the_target(small_settings):
    with Warehouse(small_settings.warehouse_path) as warehouse:
        warehouse.execute("UPDATE art_plan_strategies SET served_fraction = 0.97996")
        warehouse.execute("UPDATE art_plan_surge_outcomes SET served_fraction = 0.97996")
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        assert [row[2] for row in _cells(app, "#strategies")] == ["97.996%", "97.996%"]
        assert [row[6] for row in _cells(app, "#surge-states")] == ["97.996%", "97.996%"]


@pilot_test
async def test_a_certain_storm_is_not_described_with_assumed_probabilities(small_settings):
    with Warehouse(small_settings.warehouse_path) as warehouse:
        warehouse.execute("DELETE FROM art_capacity_surge_states WHERE surge_m = 0")
        warehouse.execute("UPDATE art_capacity_surge_states SET probability = 1.0")
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        note = _text(app, "#protection-note")
        assert "The storm is certain in this run." in note
        assert "probabilities" not in note


@pilot_test
async def test_forecast_tab_shows_the_chart_and_the_backtest(small_settings):
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("2")
        assert app.query_one(TabbedContent).active == "forecast"
        assert "2027-01-04" in _text(app, "#forecast-chart")
        assert _cells(app, "#backtest")[0] == ["gbm", "7", "0.300", "75.0%", "6"]
        assert _cells(app, "#backtest")[1][3] == ""  # a missing coverage is blank, not "nan"
        assert _cells(app, "#month-ahead") == [["gbm", "5.0%", "+2.0%"], ["seasonal_naive", "12.0%", "-4.0%"]]


@pilot_test
async def test_assets_tab_shows_health_findings_and_flood_depths(small_settings):
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("3")
        assert app.query_one(TabbedContent).active == "assets"
        assert _cells(app, "#health")[0] == ["CS-A", "40", "0.90", "ALERT"]
        assert ["CS-A", "crack", "2", "0.70"] in _cells(app, "#findings")
        assert _cells(app, "#flood")[0] == ["CS-A", "1.50", "2.50"]


@pilot_test
async def test_ask_tab_shows_an_offline_answer_with_mode_sql_and_rows(small_settings):
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("4")
        question = app.query_one("#question", Input)
        question.focus()
        question.value = "Which month of the plan has the highest nomination?"
        await pilot.press("enter")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert "offline-benchmark" in _text(app, "#ask-meta")
        assert "art_supply_plan" in _text(app, "#ask-sql")
        assert _cells(app, "#ask-rows") == [["2027-02-01", "600.0"]]


@pilot_test
async def test_lineage_tab_lists_what_an_artifact_was_computed_from(small_settings):
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE) as pilot:
        await pilot.press("5")
        picker = app.query_one("#artifacts", OptionList)
        assert picker.option_count == 4
        picker.focus()
        picker.highlighted = picker.get_option_index(f"{NEW}-brief")
        await pilot.press("enter")
        await pilot.pause()
        assert [row[:2] for row in _cells(app, "#upstream")] == [
            ["1", "decision.plan"],
            ["2", "forecast.train"],
            ["2", "lakehouse.build"],
        ]


@pilot_test
async def test_without_a_run_the_console_says_to_run_the_demo(tmp_path):
    app = CitygateConsole(Settings(data_dir=tmp_path))
    async with app.run_test(size=SIZE) as pilot:
        assert "citygate demo" in _text(app, "#banner")
        assert app.sub_title == "no run"
        await pilot.press("4")
        app.query_one("#question", Input).focus()
        await pilot.press("x", "enter")
        assert "No run yet" in _text(app, "#ask-meta")


@pilot_test
async def test_the_learn_tab_runs_an_academy_session_when_the_academy_exists(small_settings):
    pytest.importorskip("citygate.academy.play")
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE) as pilot:
        assert "learn" in {pane.id for pane in app.query("TabPane")}
        await pilot.press("6")
        await pilot.click("#learn-start")
        learner_input = app.query_one("#learn-input", Input)
        for _ in range(100):  # the session runs in a thread; wait until it asks its first question
            await pilot.pause(0.1)
            if not learner_input.disabled:
                break
        assert not learner_input.disabled
        learner_input.value = "1"
        await pilot.press("enter")
        await pilot.pause()
        log = "\n".join(line.text for line in app.query_one("#learn-log", RichLog).lines)
        assert "> 1" in log  # the answer reached the session and was echoed


@pilot_test
async def test_plan_tab_says_how_small_a_move_would_let_one_plan_meet_the_service_target(small_settings):
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        assert (
            "One plan would meet R2 with any one of these alone: 0.2% less demand or 0.3% more pipeline capacity; the "
            "capacities and limits are assumptions of the twin, not data."
        ) in _text(app, "#service-target-note")


@pilot_test
async def test_plan_tab_names_no_move_for_a_run_that_stored_none(small_settings):
    app = CitygateConsole(small_settings, run_id=OLD)
    async with app.run_test(size=SIZE):
        assert "One plan would meet R2" not in _text(app, "#service-target-note")


NO_PREVIOUS_RUN = "No earlier run of this graph in the warehouse finished ok with a plan to compare with."


@pilot_test
async def test_plan_tab_shows_the_plan_month_by_month_with_a_total(small_settings):
    app = CitygateConsole(small_settings)
    async with app.run_test(size=(100, 50)):
        assert _cells(app, "#monthly") == [
            ["2027-01", "200", "no", "none", "90", "0", "20", "0", "0"],
            ["2027-02", "600", "yes", "CS-B", "280", "30", "0", "15", "2"],
            ["2027-03", "400", "no", "none", "190", "10", "0", "0", "0"],
            ["total", "1,200", "1 mo", "1", "560", "40", "20", "15", "2"],
        ]
        table = app.query_one("#monthly", DataTable)
        assert table.virtual_size.width <= table.size.width  # no sideways scroll at 100 columns


@pilot_test
async def test_plan_tab_leaves_the_flows_blank_for_a_run_that_did_not_store_them(small_settings):
    with Warehouse(small_settings.warehouse_path) as warehouse:
        warehouse.execute("UPDATE art_supply_plan SET expected_unserved_mmcf = NULL")
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        assert [row[-1] for row in _cells(app, "#monthly")] == ["", "", "", ""]


@pilot_test
async def test_plan_tab_says_when_there_is_no_previous_run(small_settings):
    app = CitygateConsole(small_settings, run_id=OLD)
    async with app.run_test(size=SIZE):
        assert _text(app, "#changes") == NO_PREVIOUS_RUN


@pilot_test
async def test_plan_tab_lists_what_moved_since_the_previous_run(small_settings):
    add_plan_changes(small_settings)
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        note = _text(app, "#changes")
        assert f"Compared with run {OLD}" in note
        assert "  2027-02  300 to 600 MMcf (+300)" in note
        assert "Peaking months added: 2027-03\nPeaking months dropped: none" in note
        assert "  CS-B  2027-01 to 2027-02" in note
        assert "Expected cost, in sample: $10.00M to $20.00M (+$10.00M)" in note
        assert "Expected demand over the plan year, MMcf: 560 to 560 (0)" in note
        assert "Settings that differ: none" in note


@pilot_test
async def test_plan_tab_does_not_compare_with_a_run_of_another_graph(small_settings):
    move_to_another_graph(small_settings, OLD)
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        assert _text(app, "#changes") == NO_PREVIOUS_RUN


@pilot_test
async def test_plan_tab_does_not_compare_with_a_failed_run(small_settings):
    with Warehouse(small_settings.warehouse_path) as warehouse:
        warehouse.execute("UPDATE runs SET status = 'failed' WHERE run_id = ?", [OLD])
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        assert _text(app, "#changes") == NO_PREVIOUS_RUN


@pilot_test
async def test_plan_tab_says_which_figures_the_previous_run_did_not_store(small_settings):
    add_plan_changes(small_settings)
    with Warehouse(small_settings.warehouse_path) as warehouse:
        warehouse.execute("DELETE FROM art_plan_strategy_outcomes WHERE run_id = ?", [OLD])
    app = CitygateConsole(small_settings)
    async with app.run_test(size=SIZE):
        note = _text(app, "#changes")
        assert "Expected cost, in sample: not stored to $20.00M (change not stored)" in note
        assert "nan" not in note
