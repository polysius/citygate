"""Response models of the HTTP API. Optional numbers are None where the warehouse holds NaN."""

from __future__ import annotations

from pydantic import BaseModel, Field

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


class SurgeState(BaseModel):
    """One storm surge the plan weighs. A loss is the share of the resource gone in the worst plan month."""

    surge_m: float
    probability: float
    pipeline_lost: float | None
    peaking_lost: float | None
    storage_lost: float | None
    expected_cost_musd: float | None  # of the optimised plan if this surge happens, mean over weather years
    served_fraction: float | None


class PlanMonth(BaseModel):
    month: str
    nomination_mmcf: float | None
    peaking_active: bool
    mean_demand_mmcf: float | None
    pipeline_cap_mmcf: float | None
    peaking_cap_mmcf: float | None
    storage_cap_mmcf: float | None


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


class PlanResponse(BaseModel):
    run_id: str
    months: list[PlanMonth]
    peaking_months: list[str]
    strategies: list[Strategy]
    maintenance: list[Overhaul]  # empty when no overhaul could be moved
    program_reduction_mmcf: float | None
    flood_risk_premium_musd: float | None  # what flood risk adds to the optimised plan's expected cost
    surge_states: list[SurgeState]  # empty for a run that did not weigh storm surges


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
