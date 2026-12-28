"""The HTTP API over the warehouse's latest successful run.

Every route reads the warehouse read-only and opens it per request, so a ``citygate run`` can write
between requests. Nothing here authenticates callers: bind it to 127.0.0.1 (the default of
``citygate serve``) or put a proxy in front.
"""

import threading
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated

import duckdb
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from PIL import Image

from citygate.agent.guardrails import RateLimiter
from citygate.ask import build_agent
from citygate.console import data
from citygate.console.data import records
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.decision.capacity_bound import BoundSummary
from citygate.report.inputs import BeforeAfter, PlanChanges
from citygate.report.sections_plan import SERVICE_TARGET
from citygate.serve import models
from citygate.vision import serve as vision_serve
from citygate.vision.embedders import HandcraftedEmbedder
from citygate.vision.search import GalleryItems, Match, Searcher

NO_RUN_HINT = "no successful run yet: run `citygate demo` first"
LIBRARY_SQL = "SELECT image_id, label, path FROM dim_defect_library ORDER BY image_id"


class DefectLibrarySearcher:
    """The vision module's ``Searcher`` over ``dim_defect_library``, built when the first photo arrives.

    Building embeds every library photo, so it waits for a request rather than slowing the server's start,
    and it works when the warehouse is filled after the server starts.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._searcher: Searcher | None = None

    def _get(self) -> Searcher:
        with self._lock:
            if self._searcher is None:
                self._searcher = self._build()
            return self._searcher

    def _build(self) -> Searcher:
        if not self._settings.warehouse_path.exists():
            raise HTTPException(404, "no defect library yet: run `citygate demo` first")
        with Warehouse(self._settings.warehouse_path, read_only=True) as warehouse:
            if not warehouse.has_table("dim_defect_library"):
                raise HTTPException(404, "no defect library yet: run `citygate demo` first")
            library = warehouse.query(LIBRARY_SQL)
        if library.empty:
            raise HTTPException(404, "the defect library is empty")
        try:
            photos = []
            for relative in library["path"]:
                with Image.open(self._settings.resolve(relative)) as photo:
                    photos.append(photo.convert("RGB"))
        except OSError as error:
            raise HTTPException(503, f"the defect library photos cannot be read: {error}") from error
        items = GalleryItems(images=library["image_id"].tolist(), labels=library["label"].tolist())
        return Searcher.from_images(HandcraftedEmbedder(), photos, items)

    @property
    def gallery_size(self) -> int:
        return self._get().gallery_size

    def search(self, image: Image.Image, k: int) -> list[Match]:
        return self._get().search(image, k)


@dataclass(frozen=True)
class RunScope:
    """A read-only warehouse and the run a request is about."""

    warehouse: Warehouse
    run_id: str


def create_app(settings: Settings, *, live: bool = False, searcher=None) -> FastAPI:
    """Build the API. ``live`` lets POST /ask call Claude; ``searcher`` replaces the defect library search (tests)."""
    app = FastAPI(title="citygate")
    mode = "live" if live else "offline"
    ask_limiter = RateLimiter()

    def read_warehouse() -> Iterator[Warehouse | None]:
        """A read-only warehouse for one request; None before the first run has created the file."""
        if not settings.warehouse_path.exists():
            yield None
            return
        try:
            warehouse = Warehouse(settings.warehouse_path, read_only=True)
        except duckdb.IOException as error:  # another process is writing the file
            raise HTTPException(503, f"the warehouse is busy: {error}") from error
        try:
            yield warehouse
        finally:
            warehouse.close()

    def current_run(
        warehouse: Annotated[Warehouse | None, Depends(read_warehouse)],
        run_id: Annotated[str | None, Query(description="a run to read instead of the latest successful one")] = None,
    ) -> RunScope:
        if warehouse is None:
            raise HTTPException(404, NO_RUN_HINT)
        resolved = data.resolve_run_id(warehouse, run_id)
        if resolved is None:
            raise HTTPException(404, f"no run {run_id!r}" if run_id else NO_RUN_HINT)
        return RunScope(warehouse, resolved)

    OptionalWarehouse = Annotated[Warehouse | None, Depends(read_warehouse)]
    Scope = Annotated[RunScope, Depends(current_run)]

    @app.get("/health", response_model=models.Health)
    def health(warehouse: OptionalWarehouse) -> models.Health:
        latest = data.resolve_run_id(warehouse, None) if warehouse is not None else None
        return models.Health(status="ok", mode=mode, latest_run_id=latest)

    @app.get("/runs", response_model=list[models.Run])
    def runs(warehouse: OptionalWarehouse) -> list[models.Run]:
        return [] if warehouse is None else [_run(row) for row in records(data.list_runs(warehouse))]

    @app.get("/runs/latest", response_model=models.Run)
    def latest_run(scope: Scope) -> models.Run:
        row = next(row for row in records(data.list_runs(scope.warehouse)) if row["run_id"] == scope.run_id)
        return _run(row)

    @app.get("/plan", response_model=models.PlanResponse)
    def plan(scope: Scope) -> models.PlanResponse:
        months = records(data.plan_by_month(scope.warehouse, scope.run_id))
        strategies = data.strategies(scope.warehouse, scope.run_id)
        surge_cases = data.surge_cases(scope.warehouse, scope.run_id)
        ceiling = data.capacity_ceiling(surge_cases)
        return models.PlanResponse(
            run_id=scope.run_id,
            months=[models.PlanMonth(**month) for month in months],
            peaking_months=[month["month"] for month in months if month["peaking_active"]],
            strategies=[_strategy(row, ceiling) for row in records(strategies)],
            maintenance=[
                models.Overhaul(**job) for job in records(data.maintenance_schedule(scope.warehouse, scope.run_id))
            ],
            program_reduction_mmcf=data.program_reduction_mmcf(scope.warehouse, scope.run_id),
            flood_risk_premium_musd=data.flood_risk_premium_musd(strategies),
            surge_states=[
                models.SurgeState(**s) for s in records(data.surge_states(scope.warehouse, scope.run_id))
            ],
            site_protection=[
                models.SiteProtection(**row)
                for row in records(data.site_protection(scope.warehouse, scope.run_id))
            ],
            service_target=[
                models.ServiceTarget(**_with_listed_commitments(row))
                for row in records(data.service_target(scope.warehouse, scope.run_id))
            ],
            break_even=[models.BreakEven(**row) for row in records(data.break_even(scope.warehouse, scope.run_id))],
            weather_information=[
                models.WeatherInformation(**_with_listed_commitments(row))
                for row in records(data.weather_information(scope.warehouse, scope.run_id))
            ],
            trended_weather_years=data.requested_weather_trend(scope.warehouse, scope.run_id),
            trend_f_per_year=data.weather_trend_f_per_year(scope.warehouse, scope.run_id),
            capacity_ceiling=None if ceiling is None else _capacity_ceiling(ceiling),
            capacity_bound_cases=[] if ceiling is None else [_bound_case(row) for row in records(surge_cases)],
            since_previous=_since_previous(data.changes_since_previous(scope.warehouse, scope.run_id)),
        )

    @app.get("/capacity", response_model=models.CapacityResponse)
    def capacity(scope: Scope) -> models.CapacityResponse:
        return models.CapacityResponse(
            run_id=scope.run_id,
            by_month=[
                models.CapacityMonth(**r) for r in records(data.capacity_by_month(scope.warehouse, scope.run_id))
            ],
            derates=[models.Derate(**r) for r in records(data.derates(scope.warehouse, scope.run_id))],
        )

    @app.get("/forecast", response_model=models.ForecastResponse)
    def forecast(scope: Scope) -> models.ForecastResponse:
        points = data.forecast_points(scope.warehouse, scope.run_id)
        return models.ForecastResponse(
            run_id=scope.run_id,
            series_id=None if points.empty else points["series_id"].iloc[0],
            champion=None if points.empty else points["model"].iloc[0],
            points=[
                models.ForecastPoint(**r) for r in records(points.drop(columns=["series_id", "model"], errors="ignore"))
            ],
            backtest=[models.BacktestRow(**r) for r in records(data.backtest(scope.warehouse, scope.run_id))],
        )

    @app.get("/recommendations/{customer_id}", response_model=models.RecommendationsResponse)
    def recommendations(customer_id: str, scope: Scope) -> models.RecommendationsResponse:
        offers = data.recommendations(scope.warehouse, scope.run_id, customer_id)
        if offers.empty:
            raise HTTPException(404, f"no recommendations for customer {customer_id!r} in run {scope.run_id}")
        return models.RecommendationsResponse(
            run_id=scope.run_id,
            customer_id=customer_id,
            offers=[models.Offer(**r) for r in records(offers.drop(columns=["customer_id"]))],
        )

    @app.get("/lineage/{artifact_id}", response_model=models.LineageResponse)
    def lineage(artifact_id: str, scope: Scope) -> models.LineageResponse:
        graph = data.load_lineage(scope.warehouse, scope.run_id)
        if not graph.has(artifact_id):
            owner = data.artifact_run_id(scope.warehouse, artifact_id)
            hint = f"; it belongs to run {owner}, pass ?run_id={owner}" if owner else ""
            raise HTTPException(404, f"no artifact {artifact_id!r} in run {scope.run_id}{hint}")
        upstream = [models.UpstreamArtifact(**vars(entry)) for entry in graph.upstream(artifact_id)]
        return models.LineageResponse(run_id=scope.run_id, artifact_id=artifact_id, upstream=upstream)

    @app.post("/ask", response_model=models.AskResponse)
    def ask(body: models.AskRequest, request: Request, warehouse: OptionalWarehouse) -> models.AskResponse:
        if warehouse is None:
            raise HTTPException(404, NO_RUN_HINT)
        client_address = request.client.host if request.client else "unknown"
        agent = build_agent(warehouse, live=live, rate_limiter=ask_limiter)
        answer = agent.ask(body.question, user_id=client_address)
        return models.AskResponse(
            question=answer.question,
            live=live,
            mode=answer.mode,
            status=str(answer.status),
            sql=answer.sql,
            columns=list(answer.columns),
            rows=[[data.plain(value) for value in row] for row in answer.rows],
            text=answer.text,
            citations=[models.CitationResponse(**vars(c)) for c in answer.citations],
            attempts=answer.attempts,
            error=answer.error,
        )

    @app.get("/brief/latest", response_class=HTMLResponse)
    def brief(scope: Scope) -> HTMLResponse:
        path = data.brief_path(scope.warehouse, scope.run_id)
        if path is None:
            raise HTTPException(404, f"run {scope.run_id} wrote no brief")
        file = settings.resolve(path)
        if not file.is_file():
            raise HTTPException(404, f"the brief file {file} is gone")
        return HTMLResponse(file.read_text(encoding="utf-8"))

    app.mount("/inspect", vision_serve.create_app(searcher or DefectLibrarySearcher(settings)))
    return app


def _strategy(row: dict, ceiling: BoundSummary | None) -> models.Strategy:
    is_limit = data.worst_case_is_capacity_limit(row["lowest_served_fraction"], ceiling)
    return models.Strategy(**row, worst_case_is_capacity_limit=is_limit)


def _first_of(month: str | None) -> str | None:
    """A YYYY-MM month as the date the other month fields of the response use."""
    return None if month is None else f"{month}-01"


def _change(figure: BeforeAfter | None) -> models.Change | None:
    if figure is None:
        return None
    return models.Change(before=figure.before, after=figure.after, change=figure.change)


def _since_previous(changes: PlanChanges | None) -> models.SincePrevious | None:
    if changes is None:
        return None
    return models.SincePrevious(
        previous_run_id=changes.previous_run_id,
        moved_months=[
            models.MovedMonth(month=_first_of(month), before_mmcf=moved.before, after_mmcf=moved.after)
            for month, moved in changes.moved_months
        ],
        peaking_months_added=[_first_of(month) for month in changes.peaking_added],
        peaking_months_dropped=[_first_of(month) for month in changes.peaking_dropped],
        moved_overhauls=[
            models.MovedOverhaul(asset_id=asset, before_month=_first_of(before), after_month=_first_of(after))
            for asset, before, after in changes.moved_overhauls
        ],
        cost_on_held_out_weather=changes.cost_on_held_out_weather,
        expected_cost_musd=_change(changes.expected_cost_musd),
        lowest_served_fraction=_change(changes.lowest_served_fraction),
    )


def _listed(joined: str | None) -> list[str]:
    """The warehouse keeps a list, such as the resources at their limit, as one comma-separated string."""
    return joined.split(", ") if joined else []


def _with_listed_commitments(row: dict) -> dict:
    # A missing list stays None, so that "not applicable" does not read as "none committed".
    commitments = {
        column: None if row[column] is None else _listed(row[column])
        for column in ("peaking_months", "overhaul_months")
    }
    return {**row, **commitments}


def _capacity_ceiling(ceiling: BoundSummary) -> models.CapacityCeiling:
    return models.CapacityCeiling(
        service_target=SERVICE_TARGET,
        lowest_served_fraction=ceiling.lowest_served_fraction,
        shortfall_mmcf=ceiling.shortfall_mmcf,
        limits=_listed(ceiling.limits),
    )


def _bound_case(row: dict) -> models.CapacityBoundCase:
    return models.CapacityBoundCase(**{**row, "capacity_bound_limits": _listed(row["capacity_bound_limits"])})


def _run(row: dict) -> models.Run:
    return models.Run(
        run_id=row["run_id"],
        graph=row["graph"],
        status=row["status"],
        variables=row["variables_json"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
    )
