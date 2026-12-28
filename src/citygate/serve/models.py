"""Response models of the HTTP API. Optional numbers are None where the warehouse holds NaN."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from citygate.agent.guardrails import MAX_QUESTION_CHARS


class Health(BaseModel):
    status: str
    mode: str  # "offline" or "live": which agent POST /ask uses
    latest_run_id: str | None


class Run(BaseModel):
    run_id: str
    graph: str
    status: str
    variables: str  # the what-if variables of the run, as JSON text
    started_at: str | None
    finished_at: str | None


class Strategy(BaseModel):
    strategy: str
    expected_cost_musd: float | None
    served_fraction: float | None
    # None on the held-out rows, which are not fitted without flood.
    expected_cost_without_flood_risk_musd: float | None
    flood_risk_premium_musd: float | None
    # The single worst case: the lowest served fraction in any fitted weather year under any surge. None on
    # the held-out rows and for runs written before it was stored.
    lowest_served_fraction: float | None
    # True when that worst case misses the service target and sits at the capacity ceiling: the listed
    # resources are at their limits, so no commitment could do better. None without a worst case or ceiling.
    worst_case_is_capacity_limit: bool | None
    # The expected cost and single worst case of the same commitments on the latest 30 weather years, so that
    # runs fitted to different windows can be compared. None on the held-out rows and for older runs.
    reference_expected_cost_musd: float | None
    reference_lowest_served_fraction: float | None


class SiteProtection(BaseModel):
    """The optimised plan re-solved with one flooded site protected from flood."""

    asset_id: str  # "every site" for the row that protects all of them at once
    resource: str | None  # what the site feeds; None for "every site"
    protected_cost_musd: float | None  # expected cost with the protection
    # Expected cost saved in the plan year, under assumed surge probabilities or a storm set as certain. Unserved
    # gas costs the filed penalty only, and repair costs and safety are left out, so on those counts it
    # understates what protection is worth. Seeing each year's demand in advance could bias it either way.
    value_musd: float | None
    lowest_served_fraction: float | None  # single worst case with the protection


class ServiceTarget(BaseModel):
    """The cheapest plan that meets the service target in every weather year and surge, for one protection."""

    model_config = ConfigDict(extra="allow")  # columns a newer study stores pass through

    asset_id: str  # "no site" for nothing protected, "every site" for all of them at once
    # "met", "ceiling_short" (today's contracted capacity rules the target out), "infeasible" (no one plan
    # serves every case), or another text a newer study stores. Only "met" means the target is met.
    status: str
    ceiling_served_fraction: float | None  # the most any commitment could serve in the worst case
    # The rest is None unless the status is "met".
    expected_cost_musd: float | None  # leaves out the cost of the protection itself
    added_cost_musd: float | None  # above the optimised plan, which has no target
    protection_value_musd: float | None  # None also for "no site" and when "no site" has no cost
    lowest_served_fraction: float | None  # single worst case
    nominated_mmcf: float | None  # pipeline gas over the plan year
    peaking_months: list[str] | None  # "YYYY-MM"; empty when no peaking is contracted
    overhaul_months: list[str] | None  # "asset_id YYYY-MM"


class BreakEven(BaseModel):
    """The smallest move in one assumption that lets one plan meet the service target, moved alone."""

    input: str
    source: str  # "real" or "synthetic" data
    direction: str  # "up" or "down"
    ceiling_move: float | None  # share of today's value; each weather year and surge served on its own
    plan_move: float | None  # share of today's value; one plan serves every case. None when none was found
    cost_musd: float | None  # expected cost of that plan
    added_cost_musd: float | None  # that cost less today's optimised plan's
    relative_gap: float | None
    status: str


class WeatherInformation(BaseModel):
    """One way of planning for the weather, costed on the weather years the optimised plan was fitted to."""

    # "optimised", "mean_weather" (planned for an average winter) or "perfect_weather_foresight"
    plan: str
    expected_cost_musd: float | None
    # The rest is None for perfect foresight, which commits differently in every weather year.
    lowest_served_fraction: float | None  # single worst case
    nominated_mmcf: float | None  # pipeline gas over the plan year
    peaking_months: list[str] | None  # "YYYY-MM"; empty when no peaking is contracted
    overhaul_months: list[str] | None  # "asset_id YYYY-MM"
    relative_gap: float | None = None  # how far the fit may sit above its optimum; None for foresight and old runs


class CapacityCeiling(BaseModel):
    """The most any commitment could serve in the worst weather year and storm surge, ignoring cost."""

    service_target: float
    lowest_served_fraction: float
    shortfall_mmcf: float  # the most gas any case lacks for the target at its ceiling
    # In that case, more of each listed resource would serve more. It does not mean one alone closes the gap.
    limits: list[str]


class CapacityBoundCase(BaseModel):
    """One weather year under one surge state: the optimised plan's service beside the ceiling."""

    weather_year: int
    surge_m: float
    served_fraction: float | None
    capacity_bound_served_fraction: float | None
    capacity_bound_unserved_mmcf: float | None
    capacity_bound_limits: list[str]  # empty when the ceiling serves all demand


class SurgeState(BaseModel):
    """One storm surge the plan weighs. A loss is the share of the resource gone in the worst plan month."""

    surge_m: float
    probability: float
    pipeline_lost: float | None
    peaking_lost: float | None
    storage_lost: float | None
    expected_cost_musd: float | None  # of the optimised plan if this surge happens, mean over weather years
    served_fraction: float | None
    ceiling_served_fraction: float | None  # lowest ceiling of any weather year; None for runs without ceilings


class PlanMonth(BaseModel):
    month: str
    nomination_mmcf: float | None
    peaking_active: bool
    mean_demand_mmcf: float | None
    pipeline_cap_mmcf: float | None
    peaking_cap_mmcf: float | None
    storage_cap_mmcf: float | None
    # What the plan expects once the weather is known; None for runs written before it stored these by month.
    expected_storage_withdrawn_mmcf: float | None = None
    expected_storage_injected_mmcf: float | None = None
    expected_peaking_mmcf: float | None = None
    expected_unserved_mmcf: float | None = None


class Overhaul(BaseModel):
    """When one turbine overhaul may be done and when the plan does it; months are first-of-month dates."""

    asset_id: str
    earliest_month: str
    latest_month: str
    rule_month: str  # where the planner's usual date falls
    chosen_month: str
    # False also when the plan starts the job earlier inside its usual month; None for runs written before
    # the plan recorded it.
    kept_usual_date: bool | None


class Change(BaseModel):
    """One figure in the previous run and in this one; None where a run did not store it."""

    before: float | None
    after: float | None
    change: float | None  # None unless both runs stored the figure


class MovedMonth(BaseModel):
    month: str
    before_mmcf: float
    after_mmcf: float


class MovedOverhaul(BaseModel):
    asset_id: str
    before_month: str | None  # None when that run did not schedule it
    after_month: str | None


class SincePrevious(BaseModel):
    """What moved since the latest earlier run of this graph with a plan. Months are first-of-month dates."""

    previous_run_id: str
    moved_months: list[MovedMonth]  # pipeline nominations that moved by more than 1% or 100 MMcf
    peaking_months_added: list[str]
    peaking_months_dropped: list[str]
    moved_overhauls: list[MovedOverhaul]
    cost_on_held_out_weather: bool  # False when the two expected costs are in sample
    expected_cost_musd: Change
    lowest_served_fraction: Change  # single worst case


class PlanResponse(BaseModel):
    run_id: str
    months: list[PlanMonth]
    peaking_months: list[str]
    strategies: list[Strategy]
    maintenance: list[Overhaul]  # empty when no overhaul could be moved
    program_reduction_mmcf: float | None
    flood_risk_premium_musd: float | None  # what flood risk adds to the optimised plan's expected cost
    surge_states: list[SurgeState]  # empty for a run that did not weigh storm surges
    site_protection: list[SiteProtection]  # most valuable first; empty for a run that did not value it
    service_target: list[ServiceTarget]  # nothing protected first; empty for a run that did not price the target
    break_even: list[BreakEven]  # least move first; empty when the optimised plan meets the target, and for old runs
    # The optimised plan, the plan for an average winter and perfect foresight; empty for a run without them.
    weather_information: list[WeatherInformation]
    trended_weather_years: bool  # whether the run moved its weather years along the warming trend
    trend_f_per_year: float | None  # that trend in degrees F a year; None for years replayed as recorded
    capacity_ceiling: CapacityCeiling | None  # None for runs written before ceilings were stored
    capacity_bound_cases: list[CapacityBoundCase]  # empty for runs written before ceilings were stored
    since_previous: SincePrevious | None  # None without an earlier run to compare with


class CapacityMonth(BaseModel):
    month: str
    pipeline: float | None  # share of the resource available, 0 to 1
    peaking: float | None
    storage: float | None


class Derate(BaseModel):
    asset_id: str
    resource: str
    reason: str | None
    lost: float | None  # asset-months of capacity lost


class CapacityResponse(BaseModel):
    run_id: str
    by_month: list[CapacityMonth]
    derates: list[Derate]


class ForecastPoint(BaseModel):
    target_date: str
    step: int
    point: float | None
    lower_80: float | None
    upper_80: float | None
    lower_95: float | None
    upper_95: float | None


class BacktestRow(BaseModel):
    model: str
    horizon_days: int
    mase: float | None
    coverage_80: float | None
    folds: int
    drift_psi: float | None
    # Whole months forecast from the eve of their first day; one value per model, repeated on every horizon.
    # None for runs written before the score.
    month_ahead_mape: float | None
    month_ahead_bias: float | None  # mean signed error; positive means the model forecasts months too high


class ForecastResponse(BaseModel):
    run_id: str
    series_id: str | None
    champion: str | None
    points: list[ForecastPoint]
    backtest: list[BacktestRow]


class Offer(BaseModel):
    offer_id: str
    rank: int
    score: float | None
    enroll_probability: float | None


class RecommendationsResponse(BaseModel):
    run_id: str
    customer_id: str
    offers: list[Offer]


class UpstreamArtifact(BaseModel):
    artifact_id: str
    kind: str
    node_type: str
    depth: int  # 1 is a direct input


class LineageResponse(BaseModel):
    run_id: str
    artifact_id: str
    upstream: list[UpstreamArtifact]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)


class CitationResponse(BaseModel):
    doc_id: str
    page: int
    section: str


class AskResponse(BaseModel):
    question: str
    live: bool  # whether the server was started with --live
    mode: str  # what answered: "live" or "offline-benchmark"
    status: str
    sql: str
    columns: list[str]
    rows: list[list]
    text: str
    citations: list[CitationResponse]
    attempts: int
    error: str
