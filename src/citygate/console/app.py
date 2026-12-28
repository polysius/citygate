"""The terminal console: one tab per question an operator asks after a run."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import pandas as pd
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical, VerticalScroll
from textual.widgets import DataTable, Footer, Header, Input, OptionList, Static, TabbedContent, TabPane, Tabs
from textual.widgets.option_list import Option

from citygate.agent.answer import Answer
from citygate.agent.guardrails import RateLimiter
from citygate.ask import build_agent
from citygate.console import charts, data, theme
from citygate.core.contracts import EVERY_SITE, NO_SITE
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.decision.break_even import move_words
from citygate.decision.capacity_bound import BoundSummary
from citygate.decision.planning import CEILING_SHORT, NO_PLAN_MEETS, TARGET_MET
from citygate.forecast.scenarios import DEFAULT_WEATHER_YEARS
from citygate.report.fmt import joined, month_key, musd, plain
from citygate.report.inputs import MOVED_FRACTION, MOVED_MMCF, BeforeAfter, PlanChanges
from citygate.report.sections_changes import (
    DEFAULT_SETTING,
    NO_PREVIOUS_RUN,
    NOT_SCHEDULED,
    NOT_STORED,
    signed,
    signed_musd,
)
from citygate.report.sections_flood import storm_is_certain
from citygate.report.sections_plan import (
    SERVICE_TARGET,
    WEATHER_PLAN_LABELS,
    at_limit_clause,
    best_site_under_target,
    limits_in_words,
    service,
)

MAX_ANSWER_ROWS = 50

# The month-by-month table's expected flows: the plan column and its header.
EXPECTED_FLOW_COLUMNS = (
    ("expected_storage_withdrawn_mmcf", "withdrawn"),
    ("expected_storage_injected_mmcf", "injected"),
    ("expected_peaking_mmcf", "peak gas"),
    ("expected_unserved_mmcf", "unserved"),
)


def _academy_available() -> bool:
    """The Learn tab exists only when the academy's ``play`` does; it is built by another module."""
    try:
        from citygate.academy import play  # noqa: F401
    except ImportError:
        return False
    return True


TAB_TITLES = {"plan": "Plan", "forecast": "Forecast", "assets": "Assets", "ask": "Ask", "lineage": "Lineage"}
if _academy_available():
    TAB_TITLES["learn"] = "Learn"


def fill_table(table: DataTable, columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    """Replace a table's contents with already formatted rows."""
    table.clear(columns=True)
    table.add_columns(*columns)
    for row in rows:
        table.add_row(*(str(cell) for cell in row))


def _number(value: Any, spec: str = ",.1f") -> str:
    return "" if pd.isna(value) else format(value, spec)


def _service(fraction: float | None) -> str:
    """A served fraction as the brief prints it, so a narrow miss never reads as the target."""
    return "" if pd.isna(fraction) else service(fraction)


def _yes_no(value: bool | None) -> str:
    return "" if value is None else "yes" if value else "no"


def _commitment(months: str | None) -> str:
    """Committed months as stored. Perfect foresight has none to show, as it commits differently every year."""
    return "" if pd.isna(months) else months or "none"


def _ceiling_note(ceiling: BoundSummary | None) -> str:
    """What the capacity ceiling rules out, in the brief's words."""
    if ceiling is None:
        return "This run did not store capacity ceilings."
    served = service(ceiling.lowest_served_fraction)
    note = f"No commitment could serve more than {served} in the worst weather year and storm surge"
    if ceiling.lowest_served_fraction >= SERVICE_TARGET:
        return f"{note}, so capacity does not rule out the target."
    limits = at_limit_clause(ceiling.limits, limits_in_words(ceiling.limits)) if ceiling.limits else ""
    return (
        f"{note}. Reaching {SERVICE_TARGET:.0%} needs {ceiling.shortfall_mmcf:,.0f} MMcf more gas in the months "
        f"that run short{limits}. A worst case marked as a capacity limit is not a planning choice."
    )


def _protection_note(site_protection: pd.DataFrame, surge_states: pd.DataFrame) -> str:
    """How far to trust the value of protection, with the same caveats as RESULTS."""
    if site_protection.empty:
        return "This run did not value site protection."
    if (site_protection["asset_id"] == EVERY_SITE).all():
        return "No supply site loses capacity under these surges, so there is none to protect."
    rests_on = (
        "The storm is certain in this run."
        if not surge_states.empty and storm_is_certain(surge_states)
        else "It holds under surge probabilities the twin assumes."
    )
    return (
        "Each row re-solves the optimised plan with that protection. The saving is the most a year of protection "
        f"is worth to the plan. {rests_on} Unserved gas costs the filed penalty only, and repair costs and safety "
        "are left out, so on those counts the saving understates what protection is worth. The plan also sees each "
        "weather year's demand in advance, which could bias it either way. Protecting a site need not lift the "
        "worst case when another resource binds."
    )


TARGET_STATUS_LABELS = {
    TARGET_MET: "yes",
    CEILING_SHORT: "no, contracted capacity rules it out",
    NO_PLAN_MEETS: "no, no one plan serves every case",
}


def _cost_change(added_cost_musd: float) -> str:
    """A change in expected cost a year from the optimised plan's, in words."""
    if round(added_cost_musd, 2) == 0:
        return "the same as the optimised plan"
    direction = "more" if added_cost_musd > 0 else "less"
    return f"${abs(added_cost_musd):,.2f}M a year {direction} than the optimised plan"


def _protection_that_meets_target(study: pd.DataFrame) -> str:
    """Which protection lets a plan meet the target when nothing protected does not, and at what cost."""
    if study["asset_id"].isin([NO_SITE, EVERY_SITE]).all():
        return "no supply site floods under these surges, so there is none to protect"
    cost_note = "not counting the cost of the protection"
    site = best_site_under_target(study)
    if site is not None:
        return (
            f"protecting {site['asset_id']} meets it, and that plan is expected to cost "
            f"{_cost_change(site['added_cost_musd'])}, {cost_note}"
        )
    every_site = study[(study["asset_id"] == EVERY_SITE) & (study["status"] == TARGET_MET)]
    if every_site.empty:
        # A status other than these says nothing either way, so it must not read as a miss.
        settled = study["status"].isin(TARGET_STATUS_LABELS).all()
        return "no protection studied meets it" if settled else "no protection studied is shown to meet it"
    return (
        "protecting every flooded site at once meets it, and that plan is expected to cost "
        f"{_cost_change(every_site['added_cost_musd'].iloc[0])}, {cost_note}"
    )


def _service_target_note(study: pd.DataFrame) -> str:
    """Whether R2 can be met within today's contracts and, if not, which protection meets it."""
    if study.empty:
        return "This run did not price the service target."
    requirement = f"R2 (at least {SERVICE_TARGET:.0%} served in every fitted weather year and storm surge)"
    unprotected = study.set_index("asset_id").loc[NO_SITE]
    if unprotected["status"] == TARGET_MET:
        sentence = (
            f"{requirement} can be met within today's contracts with nothing protected, and the cheapest plan that "
            f"does is expected to cost {_cost_change(unprotected['added_cost_musd'])}."
        )
    else:
        status = unprotected["status"]
        reasons = {
            CEILING_SHORT: f"Today's contracted capacity rules out {requirement} with nothing protected",
            NO_PLAN_MEETS: (
                f"No one plan within today's contracts meets {requirement} in every case with nothing protected"
            ),
        }
        reason = reasons.get(status, (
            f"This run does not show whether {requirement} can be met within today's contracts with nothing "
            f"protected (status: {status})"
        ))
        sentence = f"{reason}; {_protection_that_meets_target(study)}."
    return f"{sentence} The caveats of the protection table apply to these costs."


def _break_even_note(moves: pd.DataFrame) -> str:
    """How small a move in one assumption would let one plan meet R2; empty when no move is known."""
    if moves.empty:
        return ""
    # A move of zero means a plan meets R2 on today's inputs, which the service target note says.
    named = [f"{r.plan_move:.1%} {move_words(r.input, r.direction)}" for r in moves.itertuples() if r.plan_move > 0]
    if not named:
        return ""
    lead = "One plan would meet R2 with" if len(named) == 1 else "One plan would meet R2 with any one of these alone:"
    return f"{lead} {joined(named, last='or')}; the capacities and limits are assumptions of the twin, not data."


def _volume(mmcf: float) -> str:
    """Whole MMcf, as the brief's monthly tables print it."""
    # round() first, so that solver noise just below zero does not print as "-0".
    return "" if pd.isna(mmcf) else f"{round(mmcf):,}"


def _monthly_rows(plan: pd.DataFrame, maintenance: pd.DataFrame) -> list[list[str]]:
    """One row per plan month, then the totals for the year."""
    if plan.empty:
        return []
    starting: dict[str, list[str]] = {}
    for job in maintenance.itertuples():
        starting.setdefault(month_key(job.chosen_month), []).append(str(job.asset_id))
    rows = [
        [
            month_key(month["month"]),
            _volume(month["nomination_mmcf"]),
            _yes_no(bool(month["peaking_active"])),
            ", ".join(sorted(starting.get(month_key(month["month"]), []))) or "none",
            _volume(month["mean_demand_mmcf"]),
            *(_volume(month[column]) for column, _ in EXPECTED_FLOW_COLUMNS),
        ]
        for month in plan.to_dict("records")
    ]
    # min_count leaves the total blank, not 0, for a run that did not store the column.
    total = {
        column: _volume(plan[column].sum(min_count=1))
        for column in ("nomination_mmcf", "mean_demand_mmcf", *(column for column, _ in EXPECTED_FLOW_COLUMNS))
    }
    peaking_months = int(plan["peaking_active"].astype(bool).sum())
    rows.append([
        "total",
        total["nomination_mmcf"],
        f"{peaking_months} mo",
        str(len(maintenance)),
        total["mean_demand_mmcf"],
        *(total[column] for column, _ in EXPECTED_FLOW_COLUMNS),
    ])
    return rows


def _moved_figure(
    label: str, figure: BeforeAfter, show: Callable[[float], str], show_change: Callable[[float], str],
) -> str:
    """One line for a figure in both runs, saying where a run did not store it."""
    before, after, change = (
        NOT_STORED if value is None else shown(value)
        for value, shown in ((figure.before, show), (figure.after, show), (figure.change, show_change))
    )
    if figure.change is None:
        change = f"change {NOT_STORED}"
    return f"{label}: {before} to {after} ({change})"


def _changes_note(changes: PlanChanges | None, has_plan: bool) -> str:
    """What moved since the previous run. It does not say which input moved which part of the plan."""
    if changes is None:
        if not has_plan:
            return "This run has no supply plan to compare."
        return NO_PREVIOUS_RUN

    lines = [f"Compared with run {changes.previous_run_id}, the latest earlier run of this graph that finished ok."]
    if changes.previous_plan_span is not None:
        first, last = changes.previous_plan_span
        lines.append(
            f"The previous run planned {first} to {last}. Months are compared only where both runs plan them, "
            "and the demand totals cover different months."
        )
    lines.append(
        f"Nominations that moved by more than {MOVED_FRACTION:.0%} or {plain(MOVED_MMCF)} MMcf: "
        f"{len(changes.moved_months) or 'none'}"
    )
    lines += [
        f"  {month}  {moved.before:,.0f} to {moved.after:,.0f} MMcf ({signed(moved.change, 0)})"
        for month, moved in changes.moved_months
    ]
    lines.append(f"Peaking months added: {', '.join(changes.peaking_added) or 'none'}")
    lines.append(f"Peaking months dropped: {', '.join(changes.peaking_dropped) or 'none'}")
    lines.append(f"Overhauls that changed: {len(changes.moved_overhauls) or 'none'}")
    lines += [
        f"  {asset}  {before or NOT_SCHEDULED} to {after or NOT_SCHEDULED}"
        for asset, before, after in changes.moved_overhauls
    ]
    basis = "held out weather years" if changes.cost_on_held_out_weather else "in sample"
    lines += [
        _moved_figure(f"Expected cost, {basis}", changes.expected_cost_musd, musd, signed_musd),
        _moved_figure(
            "Lowest served in any fitted weather year and surge", changes.lowest_served_fraction,
            service, lambda change: f"{signed(change * 100, 2)} points",
        ),
        _moved_figure(
            "Expected demand over the plan year, MMcf", changes.demand_mmcf,
            lambda value: f"{value:,.0f}", lambda change: signed(change, 0),
        ),
        _moved_figure(
            "Mean citygate price, $ per Mcf", changes.citygate_price,
            lambda value: f"{value:,.2f}", lambda change: signed(change, 2),
        ),
    ]
    lines.append(f"Settings that differ: {len(changes.changed_settings) or 'none'}")
    lines += [
        f"  {name}  {before or DEFAULT_SETTING} to {after or DEFAULT_SETTING}"
        for name, before, after in changes.changed_settings
    ]
    lines.append("This shows what moved. It does not say which input moved which part of the plan.")
    return "\n".join(lines)


class CitygateConsole(App):
    CSS = f"""
    Screen {{ background: {theme.BACKGROUND}; color: {theme.FOREGROUND}; }}
    Header, Footer {{ background: {theme.SURFACE}; color: {theme.FOREGROUND}; }}
    TabbedContent {{ height: 1fr; }}
    Tabs {{ background: {theme.SURFACE}; }}
    Tab.-active {{ color: {theme.FLAME}; }}
    Underline > .underline--bar {{ color: {theme.FLAME}; }}
    .heading {{ color: {theme.FLAME}; text-style: bold; margin: 1 0 0 0; }}
    #banner {{ color: {theme.AMBER}; padding: 0 1; }}
    #weather-information {{ height: auto; }}
    DataTable {{ height: auto; max-height: 16; background: {theme.BACKGROUND}; }}
    DataTable > .datatable--header {{ background: {theme.SURFACE}; color: {theme.FLAME}; }}
    Input {{ background: {theme.SURFACE}; border: tall {theme.BAND}; }}
    Input:focus {{ border: tall {theme.FLAME}; }}
    OptionList {{ height: 12; background: {theme.BACKGROUND}; }}
    .muted {{ color: {theme.MUTED}; }}
    """
    TITLE = "citygate"
    BINDINGS: ClassVar[list[Binding]] = [
        Binding("q", "quit", "Quit"),
        Binding("escape", "focus_tabs", "Tabs"),
        *(
            Binding(str(number), f"show_tab('{tab}')", TAB_TITLES[tab], show=False)
            for number, tab in enumerate(TAB_TITLES, start=1)
        ),
    ]

    def __init__(self, settings: Settings, *, live: bool = False, run_id: str | None = None) -> None:
        super().__init__()
        self.settings = settings
        self.live = live
        self.requested_run_id = run_id
        self.view: data.RunView | None = None
        # Each question builds a fresh agent, so the limiter must outlive them to count anything.
        self.rate_limiter = RateLimiter()

    # --- layout ---------------------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header()
        yield Static("", id="banner")
        with TabbedContent(initial="plan"):
            with TabPane("Plan", id="plan"), VerticalScroll():
                yield Static("Supply strategies", classes="heading")
                yield DataTable(id="strategies", cursor_type="row")
                yield Static(id="capacity-ceiling", classes="muted")
                yield Static(id="reference-note", classes="muted")
                with Vertical(id="weather-information"):
                    yield Static("Planning for every weather year or for an average winter", classes="heading")
                    yield DataTable(id="weather-plans", cursor_type="row")
                    yield Static(
                        "All plans are costed on the weather years the optimised plan was fitted to, which "
                        "favours it over the plan for an average winter.",
                        classes="muted",
                    )
                yield Static("Flood risk: the storm-surge states the plan weighs", classes="heading")
                yield DataTable(id="surge-states", cursor_type="row")
                yield Static(id="flood-premium", classes="muted")
                yield Static("Protecting sites from flood", classes="heading")
                yield DataTable(id="site-protection", cursor_type="row")
                yield Static(id="protection-note", classes="muted")
                yield Static("Meeting the service target", classes="heading")
                yield DataTable(id="service-target", cursor_type="row")
                yield Static(id="service-target-note", classes="muted")
                yield Static("Monthly nomination against capacity", classes="heading")
                yield Static(id="plan-bars")
                yield Static("The plan month by month, MMcf", classes="heading")
                yield DataTable(id="monthly", cursor_type="row")
                yield Static(
                    "An overhaul is listed in the month it starts. Demand, storage, peak gas and unserved are what "
                    "the plan expects over its weather years, not commitments.",
                    classes="muted",
                )
                yield Static("What changed since the previous run", classes="heading")
                yield Static(id="changes")
                yield Static("Capacity derates by asset and reason", classes="heading")
                yield DataTable(id="derates", cursor_type="row")
                yield Static("Turbine overhauls: the month the plan chose", classes="heading")
                yield DataTable(id="maintenance", cursor_type="row")
                yield Static(id="reduction", classes="muted")
            with TabPane("Forecast", id="forecast"), VerticalScroll():
                yield Static("30-day send-out forecast", classes="heading")
                yield Static(id="forecast-chart")
                yield Static("Backtest", classes="heading")
                yield DataTable(id="backtest", cursor_type="row")
                yield Static("Whole months forecast from the eve, against published totals", classes="heading")
                yield DataTable(id="month-ahead", cursor_type="row")
                yield Static("A bias above zero means the model forecasts months too high.", classes="muted")
            with TabPane("Assets", id="assets"), VerticalScroll():
                yield Static("Compressor health", classes="heading")
                yield DataTable(id="health", cursor_type="row")
                yield Static("Inspection findings", classes="heading")
                yield DataTable(id="findings", cursor_type="row")
                yield Static("Flood depths of a storm made certain with storm_surge_m", classes="heading")
                yield DataTable(id="flood", cursor_type="row")
            with TabPane("Ask", id="ask"), VerticalScroll():
                yield Input(placeholder="Ask about the twin's data, then press Enter", id="question")
                yield Static(id="ask-meta", classes="muted")
                yield Static(id="ask-sql", classes="muted")
                yield DataTable(id="ask-rows", cursor_type="row")
                yield Static(id="ask-text")
                yield Static(id="ask-sources", classes="muted")
            with TabPane("Lineage", id="lineage"), VerticalScroll():
                yield Static("Pick an artifact to see what it was computed from", classes="heading")
                yield OptionList(id="artifacts")
                yield DataTable(id="upstream", cursor_type="row")
            if _academy_available():
                from citygate.console.learn import LearnPane

                yield LearnPane(self.settings, id="learn")
        yield Footer()

    # --- loading --------------------------------------------------------------------------------

    def on_mount(self) -> None:
        self.load_run()

    def load_run(self) -> None:
        """Read the run once, then close the warehouse so ``citygate run`` can write while the console is open."""
        self.view = None
        if self.settings.warehouse_path.exists():
            with Warehouse(self.settings.warehouse_path, read_only=True) as warehouse:
                run_id = data.resolve_run_id(warehouse, self.requested_run_id)
                self.view = data.load_run(warehouse, run_id) if run_id else None
        banner = self.query_one("#banner", Static)
        if self.view is None:
            banner.update("No run yet. Run `citygate demo`, then restart the console.")
            self.sub_title = "no run"
            return
        banner.display = False
        self.sub_title = f"run {self.view.run_id}"
        self._show_plan(self.view)
        self._show_forecast(self.view)
        self._show_assets(self.view)
        self._show_lineage(self.view)

    def _show_plan(self, view: data.RunView) -> None:
        self._show_strategies(view)
        self._show_weather_information(view)
        self._show_flood_risk(view)
        self._show_site_protection(view)
        self._show_service_target(view)
        self.query_one("#plan-bars", Static).update(charts.plan_bars(view.plan))
        self._show_monthly(view)
        # Text, so that a setting's brackets are not read as markup.
        self.query_one("#changes", Static).update(Text(_changes_note(view.changes, not view.plan.empty)))
        fill_table(
            self.query_one("#derates", DataTable),
            ("asset", "resource", "reason", "asset-months lost"),
            [(r.asset_id, r.resource, r.reason, _number(r.lost, ".2f")) for r in view.derates.itertuples()],
        )
        fill_table(
            self.query_one("#maintenance", DataTable),
            ("asset", "earliest", "latest", "usual month", "chosen month", "kept usual date"),
            [
                (
                    r.asset_id,
                    *(str(m)[:7] for m in (r.earliest_month, r.latest_month, r.rule_month, r.chosen_month)),
                    data.kept_usual_date_label(r.kept_usual_date),  # a job started earlier in its month moved too
                )
                for r in view.maintenance.itertuples()
            ],
        )
        peaking = (
            [str(m)[:7] for m in view.plan.loc[view.plan["peaking_active"], "month"]] if not view.plan.empty else []
        )
        lines = [f"Peaking gas is active in: {', '.join(peaking) if peaking else 'no month'}."]
        if view.reduction_mmcf is not None:
            lines.append(f"Efficiency programs remove {view.reduction_mmcf:,.0f} MMcf of residential demand.")
        self.query_one("#reduction", Static).update("\n".join(lines))

    def _show_monthly(self, view: data.RunView) -> None:
        fill_table(
            self.query_one("#monthly", DataTable),
            (
                "month", "nominated", "peaking", "overhauls", "demand",
                *(header for _, header in EXPECTED_FLOW_COLUMNS),
            ),
            _monthly_rows(view.plan, view.maintenance),
        )

    def _show_strategies(self, view: data.RunView) -> None:
        ceiling = view.capacity_ceiling
        ceiling_served = None if ceiling is None else ceiling.lowest_served_fraction
        columns = [
            "strategy", "expected cost ($M)", "served", "flood risk premium ($M)",
            "worst case", "ceiling", "capacity limit",
        ]
        rows = [
            [
                r.strategy,
                _number(r.expected_cost_musd),
                _service(r.served_fraction),
                _number(r.flood_risk_premium_musd, ".2f"),
                _service(r.lowest_served_fraction),
                # The held-out rows have no worst case to set a ceiling beside.
                "" if pd.isna(r.lowest_served_fraction) else _service(ceiling_served),
                _yes_no(data.worst_case_is_capacity_limit(r.lowest_served_fraction, ceiling)),
            ]
            for r in view.strategies.itertuples()
        ]
        # The plan scores on the default weather only when the run asked for another window or for trended years.
        # Data with fewer complete years than the default can replay fewer than asked, so the stored count alone
        # cannot decide this.
        other_weather = view.requested_weather_year_count != DEFAULT_WEATHER_YEARS or view.trended_weather_years
        if other_weather:
            columns += [f"{DEFAULT_WEATHER_YEARS}-year cost ($M)", f"{DEFAULT_WEATHER_YEARS}-year worst case"]
            for row, r in zip(rows, view.strategies.itertuples(), strict=True):
                row += [_number(r.reference_expected_cost_musd), _service(r.reference_lowest_served_fraction)]
        fill_table(self.query_one("#strategies", DataTable), columns, rows)
        self.query_one("#capacity-ceiling", Static).update(_ceiling_note(ceiling))
        note = self.query_one("#reference-note", Static)
        note.display = other_weather
        trended = ", moved along the warming trend" if view.trended_weather_years else ""
        note.update(
            f"This run was fitted to the latest {view.weather_year_count} weather years{trended}. The "
            f"{DEFAULT_WEATHER_YEARS}-year columns score the same commitments on the latest {DEFAULT_WEATHER_YEARS} "
            "as recorded, so compare runs that replay different weather years on those."
        )

    def _show_weather_information(self, view: data.RunView) -> None:
        compared = view.weather_information
        self.query_one("#weather-information").display = not compared.empty
        fill_table(
            self.query_one("#weather-plans", DataTable),
            (
                "plan", "expected cost ($M), fitted years", "lowest single case served",
                "peaking months", "overhaul months",
            ),
            [
                (
                    WEATHER_PLAN_LABELS[r.plan],
                    _number(r.expected_cost_musd),
                    _service(r.lowest_served_fraction),
                    _commitment(r.peaking_months),
                    _commitment(r.overhaul_months),
                )
                for r in compared.itertuples()
            ],
        )

    def _show_site_protection(self, view: data.RunView) -> None:
        protection = view.site_protection
        # The every-site row alone means no site floods, which the note says in place of a table.
        has_flooded_site = not protection.empty and (protection["asset_id"] != EVERY_SITE).any()
        fill_table(
            self.query_one("#site-protection", DataTable),
            (
                "site protected", "feeds", "expected cost saved a year ($M)", "worst case with it protected",
                f"meets the {SERVICE_TARGET:.0%} target",
            ),
            [
                (
                    r.asset_id,
                    "" if pd.isna(r.resource) else r.resource,
                    _number(r.value_musd, ",.2f"),
                    _service(r.lowest_served_fraction),
                    _yes_no(None if pd.isna(r.lowest_served_fraction) else r.lowest_served_fraction >= SERVICE_TARGET),
                )
                for r in protection.itertuples()
            ]
            if has_flooded_site
            else [],
        )
        self.query_one("#protection-note", Static).update(_protection_note(protection, view.surge_states))

    def _show_service_target(self, view: data.RunView) -> None:
        fill_table(
            self.query_one("#service-target", DataTable),
            (
                "site protected", "R2 met within today's contracts", "most any commitment could serve",
                "expected cost ($M)", "change from optimised plan ($M)", "lowest single case served",
            ),
            [
                (
                    "none" if r.asset_id == NO_SITE else r.asset_id,
                    TARGET_STATUS_LABELS.get(r.status, r.status),  # an unknown status shows as stored
                    _service(r.ceiling_served_fraction),
                    _number(r.expected_cost_musd, ",.2f"),
                    _number(r.added_cost_musd, "+,.2f"),
                    _service(r.lowest_served_fraction),
                )
                for r in view.service_target.itertuples()
            ],
        )
        notes = (_service_target_note(view.service_target), _break_even_note(view.break_even))
        self.query_one("#service-target-note", Static).update("\n".join(note for note in notes if note))

    def _show_flood_risk(self, view: data.RunView) -> None:
        fill_table(
            self.query_one("#surge-states", DataTable),
            (
                "surge (m)", "chance", "pipeline lost", "peaking lost", "storage lost", "plan cost ($M)", "served",
                "lowest ceiling",
            ),
            [
                (
                    f"{r.surge_m:g}",
                    _number(r.probability, ".1%"),
                    _number(r.pipeline_lost, ".0%"),
                    _number(r.peaking_lost, ".0%"),
                    _number(r.storage_lost, ".0%"),
                    _number(r.expected_cost_musd),
                    _service(r.served_fraction),
                    _service(r.ceiling_served_fraction),
                )
                for r in view.surge_states.itertuples()
            ],
        )
        premium = data.flood_risk_premium_musd(view.strategies)
        self.query_one("#flood-premium", Static).update(
            "This run did not price flood risk."
            if premium is None
            else f"Flood risk adds ${premium:,.2f}M to the optimised plan's expected cost. "
            "Each loss is the share of the resource gone in the worst plan month."
        )

    def _show_forecast(self, view: data.RunView) -> None:
        self.query_one("#forecast-chart", Static).update(charts.forecast_chart(view.forecast))
        fill_table(
            self.query_one("#backtest", DataTable),
            ("model", "horizon (days)", "MASE", "80% coverage", "folds"),
            [
                (r.model, r.horizon_days, _number(r.mase, ".3f"), _number(r.coverage_80, ".1%"), r.folds)
                for r in view.backtest.itertuples()
            ],
        )
        fill_table(
            self.query_one("#month-ahead", DataTable),
            ("model", "MAPE", "bias"),
            [
                (r.model, _number(r.month_ahead_mape, ".1%"), _number(r.month_ahead_bias, "+.1%"))
                for r in data.month_ahead_scores(view.backtest).itertuples()
            ],
        )

    def _show_assets(self, view: data.RunView) -> None:
        fill_table(
            self.query_one("#health", DataTable),
            ("asset", "remaining life (cycles)", "anomaly score", "alert"),
            [
                (
                    r.asset_id,
                    _number(r.predicted_rul_cycles, ",.0f"),
                    _number(r.anomaly_score, ".2f"),
                    "ALERT" if r.is_alert else "",
                )
                for r in view.health.itertuples()
            ],
        )
        fill_table(
            self.query_one("#findings", DataTable),
            ("asset", "finding", "photos", "mean confidence"),
            [
                (r.asset_id, r.predicted_class, r.photos, _number(r.mean_confidence, ".2f"))
                for r in view.findings.itertuples()
            ],
        )
        fill_table(
            self.query_one("#flood", DataTable),
            ("asset", "deepest water (m)", "surge (m)"),
            [(r.asset_id, _number(r.max_depth_m, ".2f"), _number(r.surge_m, ".2f")) for r in view.flood.itertuples()],
        )

    def _show_lineage(self, view: data.RunView) -> None:
        picker = self.query_one("#artifacts", OptionList)
        picker.clear_options()
        picker.add_options(
            Option(f"{r.node_type}  ({r.kind})  {r.artifact_id}", id=r.artifact_id)
            for r in view.lineage.artifacts.itertuples()
        )

    # --- actions --------------------------------------------------------------------------------

    def action_show_tab(self, tab: str) -> None:
        self.query_one(TabbedContent).active = tab

    def action_focus_tabs(self) -> None:
        self.query_one(Tabs).focus()

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if self.view is None or event.option_list.id != "artifacts" or event.option.id is None:
            return
        upstream = self.view.lineage.upstream(event.option.id)
        fill_table(
            self.query_one("#upstream", DataTable),
            ("depth", "node", "kind", "artifact"),
            [(u.depth, u.node_type, u.kind, u.artifact_id) for u in upstream]
            or [("", "nothing: this artifact read no other artifact", "", "")],
        )

    def on_input_submitted(self, event: Input.Submitted) -> None:
        question = event.value.strip()
        if event.input.id != "question" or not question:
            return
        if self.view is None:
            self.query_one("#ask-meta", Static).update("No run yet: run `citygate demo` first.")
            return
        self.query_one("#ask-meta", Static).update("asking...")
        self.ask_question(question)

    @work(thread=True, exclusive=True)
    def ask_question(self, question: str) -> None:
        """Run the agent off the UI thread: live mode waits on the network."""
        with Warehouse(self.settings.warehouse_path, read_only=True) as warehouse:
            answer = build_agent(warehouse, live=self.live, rate_limiter=self.rate_limiter).ask(question)
        self.call_from_thread(self.show_answer, answer)

    def show_answer(self, answer: Answer) -> None:
        self.query_one("#ask-meta", Static).update(
            f"mode: {answer.mode}   status: {answer.status}   attempts: {answer.attempts}"
        )
        self.query_one("#ask-sql", Static).update(Text(answer.sql))
        fill_table(
            self.query_one("#ask-rows", DataTable),
            answer.columns,
            [[data.plain(value) for value in row] for row in answer.rows[:MAX_ANSWER_ROWS]],
        )
        self.query_one("#ask-text", Static).update(Text(answer.text or answer.error))
        sources = [f"source: {c.doc_id}, page {c.page}" for c in answer.citations]
        self.query_one("#ask-sources", Static).update("\n".join(sources))
