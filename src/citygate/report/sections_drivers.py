"""What changed the plan, the forecast, last year's revenue variance and model quality."""

from __future__ import annotations

import pandas as pd

from citygate.forecast.promote import MIN_INTERVAL_COVERAGE, MIN_RELATIVE_IMPROVEMENT
from citygate.forecast.train import MODEL_FACTORIES
from citygate.report.evidence import ClaimBook, Scope, esc, sql_literal
from citygate.report.fmt import (
    analysis,
    month_label,
    musd,
    percent,
    plain,
    signed_percent,
    table,
    tag,
    unbroken,
)
from citygate.report.inputs import BriefArtifacts, BriefContext
from citygate.vision.embedders import HandcraftedEmbedder

SYNTHETIC_NOTE = (
    "Measured on synthetic data: the customers, offers, photos and assets are generated, so these figures "
    "show the models learn the generated structure and say nothing about real customers or assets."
)


# --- What changed the plan --------------------------------------------------------------------------


def _asset_evidence(asset_id: str, arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> list[str]:
    """The health, inspection and flood rows that explain a derate on ``asset_id``."""
    items: list[str] = []
    asset = f"asset_id = {sql_literal(asset_id)}"

    health = arts.health.frame
    scope = Scope(ctx.run_id, arts.health)
    for _, row in health[(health["asset_id"] == asset_id) & health["is_alert"].astype(bool)].iterrows():
        rul, anomaly = float(row["predicted_rul_cycles"]), float(row["anomaly_score"])
        rul_cited = book.cite_artifact(
            scope, plain(rul), text=f"{asset_id}: predicted remaining life in cycles: {rul:.2f}", value=rul,
            sql=scope.select("max(predicted_rul_cycles)", "art_asset_health", asset),
        )
        anomaly_cited = book.cite_artifact(
            scope, f"{anomaly:.2f}", text=f"{asset_id}: anomaly score: {anomaly:.4f}", value=anomaly,
            sql=scope.select("max(anomaly_score)", "art_asset_health", asset),
        )
        items.append(f"Health alert: predicted remaining life {rul_cited} cycles, anomaly score {anomaly_cited}.")

    findings = arts.findings.frame
    scope = Scope(ctx.run_id, arts.findings)
    found = findings[(findings["asset_id"] == asset_id) & (findings["predicted_class"] != "clean")]
    for defect, count in found["predicted_class"].value_counts().sort_index().items():
        cited = book.cite_artifact(
            scope, str(count), text=f"{asset_id}: inspection photos classed as {defect}: {count}", value=int(count),
            recomputes=True,
            sql=scope.select("count(*)", "art_inspection_findings", asset, f"predicted_class = {sql_literal(defect)}"),
        )
        items.append(f"Inspection: {cited} photos classed as {esc(defect)}.")

    flood = arts.flood.frame
    scope = Scope(ctx.run_id, arts.flood)
    for _, row in flood[(flood["asset_id"] == asset_id) & (flood["max_depth_m"] > 0)].iterrows():
        depth = float(row["max_depth_m"])
        depth_cited = book.cite_artifact(
            scope, f"{depth:.2f} m", text=f"{asset_id}: deepest flood water in metres: {depth:.4f}", value=depth,
            sql=scope.select("max(max_depth_m)", "art_flood_impact", asset),
        )
        items.append(f"Flood: deepest water {depth_cited}.")
    return items


NO_EVIDENCE = "none found"


def _derate_rows(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> list[list[str]]:
    scope = Scope(ctx.run_id, arts.capacity)
    detail = arts.capacity.detail
    active = detail[detail["lost_fraction"] > 0].assign(reason=lambda f: f["reason"].fillna(""))
    groups = (
        active.groupby(["asset_id", "resource", "reason"])
        .agg(months=("month", "nunique"), worst=("lost_fraction", "max"))
        .reset_index()
        .sort_values(["worst", "asset_id", "resource"], ascending=[False, True, True])
    )
    rows = []
    for _, group in groups.iterrows():
        asset_id, resource, reason = str(group["asset_id"]), str(group["resource"]), str(group["reason"])
        conditions = (
            f"asset_id = {sql_literal(asset_id)}", f"resource = {sql_literal(resource)}",
            f"coalesce(reason, '') = {sql_literal(reason)}", "lost_fraction > 0",
        )
        worst = float(group["worst"])
        months = int(group["months"])
        worst_cited = book.cite_artifact(
            scope, percent(worst),
            text=f"{asset_id} {resource}: largest share lost to {reason or 'an unstated reason'}: {worst:.4f}",
            value=worst, recomputes=True,
            sql=scope.select("max(lost_fraction)", "art_capacity_derates", *conditions),
        )
        months_cited = book.cite_artifact(
            scope, str(months),
            text=f"{asset_id} {resource}: months derated for {reason or 'an unstated reason'}: {months}",
            value=months, recomputes=True,
            sql=scope.select("count(DISTINCT month)", "art_capacity_derates", *conditions),
        )
        evidence = _asset_evidence(asset_id, arts, ctx, book)
        items = "".join(f"<li>{item}</li>" for item in evidence)
        evidence_html = f"<ul>{items}</ul>" if evidence else NO_EVIDENCE
        reason_words = reason.replace(":", ": ").replace("_", " ") or "not stated"
        rows.append([
            unbroken(asset_id), esc(resource), esc(reason_words), worst_cited, months_cited, evidence_html,
        ])
    return rows


def _demand_reduction_rows(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> tuple[list[list[str]], str]:
    adjustment = arts.adjustment
    scope = Scope(ctx.run_id, adjustment)
    rows = []
    for month, reduction in zip(adjustment.months, adjustment.residential_reduction_mmcf, strict=True):
        value = float(reduction)
        stamp = pd.Timestamp(month).strftime("%Y-%m-%d")
        rows.append([esc(month_label(month)), book.cite_artifact(
            scope, f"{value:,.2f}",
            text=f"Residential demand removed by programs in {month_label(month)}, MMcf: {value:.2f}",
            value=value, recomputes=True,
            sql=scope.select(
                "coalesce(sum(reduction_mmcf), 0)", "art_demand_adjustment", f"CAST(month AS DATE) = DATE '{stamp}'"
            ),
        )])
    total = float(adjustment.residential_reduction_mmcf.sum())
    total_cited = book.cite_artifact(
        scope, f"{total:,.2f}", text=f"Residential demand removed by programs over the plan year, MMcf: {total:.2f}",
        value=total, recomputes=True, sql=scope.select("coalesce(sum(reduction_mmcf), 0)", "art_demand_adjustment"),
    )
    return rows, total_cited


def what_changed(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    scope = Scope(ctx.run_id, arts.capacity)
    detail = arts.capacity.detail
    derated = int((detail["lost_fraction"] > 0).sum())
    count_cited = book.cite_artifact(
        scope, str(derated), text=f"Capacity derate rows with a positive loss: {derated}", value=derated,
        recomputes=True,
        sql=scope.select("count(*)", "art_capacity_derates", "lost_fraction > 0"),
    )
    derate_rows = _derate_rows(arts, ctx, book)
    if derate_rows:
        derates_html = table(
            "Capacity lost by asset",
            ["Asset", "Resource", "Reason", "Largest loss", "Months affected", "Evidence behind it"], derate_rows,
            numeric=frozenset({3, 4}),
        )
        sentence = (
            "Some capacity losses have no health, inspection or flood rows behind them."
            if any(row[-1] == NO_EVIDENCE for row in derate_rows)
            else "Each capacity loss has health, inspection or flood rows beside it that explain it."
        )
    else:
        derates_html = "<p>No asset lost capacity in any month.</p>"
        sentence = (
            "With no losses, capacity did not change the plan." if arts.plan.maintenance.empty
            else "With no losses, only the movable overhauls take capacity from the plan."
        )
    reduction_rows, total_cited = _demand_reduction_rows(arts, ctx, book)
    reduction_table = table(
        "Demand removed by month", ["Month", "Residential demand removed (MMcf)"], reduction_rows,
        numeric=frozenset({1}),
    )
    return f"""<h2 id="changes">What changed the plan</h2>
<h3>Capacity lost to asset problems</h3>
<p>The run found {count_cited} cases of an asset losing capacity in a month. Overhauls whose month the plan could
choose are not counted here: see <a href="#maintenance">Turbine maintenance</a>.</p>
{derates_html}
{analysis(sentence)}
<h3>Demand removed by efficiency programs</h3>
<p>The recommended programs are expected to remove {total_cited} MMcf of residential demand over the plan year.</p>
{reduction_table}"""


# --- Forecast -----------------------------------------------------------------------------------------

DRIFT_SMALL, DRIFT_LARGE = 0.1, 0.25  # the usual population stability index bands


def _seasonal_naive(backtest: pd.DataFrame) -> str | None:
    names = [str(m) for m in backtest["model"].unique()]
    for wanted in ("seasonal_naive", "naive"):
        found = next((n for n in names if wanted in n.lower()), None)
        if found:
            return found
    return None


def champion_sql(scope: Scope) -> str:
    """The promotion rule of ``citygate.forecast.promote`` applied to the backtest rows.

    Models are walked from simplest to most complex. A model takes over only when its mean MASE
    over the horizons is clearly lower than the champion's and its worst 80 percent coverage is high
    enough. Change this query together with that rule.
    """
    ladder = ", ".join(f"({rank}, {sql_literal(name)})" for rank, name in enumerate(MODEL_FACTORIES))
    scores = scope.rows(
        "row_number() OVER (ORDER BY min(rank)) AS step, model, avg(mase) AS error, min(coverage_80) AS coverage",
        "art_forecast_backtest JOIN ladder USING (model)",
    )
    return f"""WITH RECURSIVE ladder(rank, model) AS (VALUES {ladder}),
scores AS (
{scores}
GROUP BY model
),
walk(step, champion, champion_error) AS (
SELECT step, model, error FROM scores WHERE step = 1
UNION ALL
SELECT s.step,
  CASE WHEN p.promoted THEN s.model ELSE w.champion END,
  CASE WHEN p.promoted THEN s.error ELSE w.champion_error END
FROM walk AS w
JOIN scores AS s ON s.step = w.step + 1
CROSS JOIN LATERAL (
  SELECT s.coverage >= {MIN_INTERVAL_COVERAGE} AND isfinite(s.error)
    AND s.error < w.champion_error * {1.0 - MIN_RELATIVE_IMPROVEMENT}
    AND NOT isnan(w.champion_error) AS promoted
) AS p
)
SELECT champion AS value FROM walk ORDER BY step DESC LIMIT 1"""


def _backtest_cell(
    book: ClaimBook, scope: Scope, backtest: pd.DataFrame, model: str, horizon: int, column: str, *, as_percent: bool,
) -> str:
    rows = backtest[(backtest["model"] == model) & (backtest["horizon_days"] == horizon)]
    if rows.empty:
        return "not in backtest"
    value = float(rows[column].mean())
    return book.cite_artifact(
        scope, percent(value) if as_percent else f"{value:.3f}",
        text=f"{model} at a {horizon} day horizon: {column} {value:.4f}", value=value,
        sql=scope.select(
            f"avg({column})", "art_forecast_backtest", f"model = {sql_literal(model)}", f"horizon_days = {horizon}"
        ),
    )


def _annual_totals_sql(scope: Scope, select: str, order: str = "") -> str:
    inner = scope.rows("weather_year, sum(residential_mmcf + commercial_mmcf) AS annual", "art_demand_scenarios")
    inner += "\nGROUP BY weather_year"
    return f"SELECT {select} AS value\nFROM (\n{inner}\n){order}"


def _scenario_spread(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    scenarios = arts.scenarios
    scope = Scope(ctx.run_id, scenarios)
    annual = scenarios.total_mmcf.sum(axis=1)
    years = list(scenarios.weather_years)
    # Ties go to the earlier weather year, as in the ORDER BY of the SQL that backs the claim.
    order = sorted(range(len(years)), key=lambda i: (-annual[i], years[i]))
    highest, lowest = order[0], sorted(range(len(years)), key=lambda i: (annual[i], years[i]))[0]
    count_cited = book.cite_artifact(
        scope, str(len(years)), text=f"Number of weather-year demand scenarios: {len(years)}", value=len(years),
        recomputes=True, sql=scope.select("count(DISTINCT scenario)", "art_demand_scenarios"),
    )

    def cite_extreme(shown_label: str, index: int, aggregate: str, direction: str) -> str:
        total = float(annual[index])
        total_cited = book.cite_artifact(
            scope, plain(total), text=f"Annual demand in the {shown_label} scenario, MMcf: {total:.2f}", value=total,
            recomputes=True, sql=_annual_totals_sql(scope, f"{aggregate}(annual)"),
        )
        year_cited = book.cite_artifact(
            scope, str(years[index]), text=f"Weather year of the {shown_label} scenario: {years[index]}",
            value=int(years[index]), recomputes=True,
            sql=_annual_totals_sql(scope, "weather_year", f"\nORDER BY annual {direction}, weather_year\nLIMIT 1"),
        )
        return f"{total_cited} MMcf in weather year {year_cited}"

    spread = float(annual[highest] - annual[lowest])
    spread_cited = book.cite_artifact(
        scope, plain(spread), text=f"Spread between the highest and lowest annual demand, MMcf: {spread:.2f}",
        value=spread, recomputes=True, sql=_annual_totals_sql(scope, "max(annual) - min(annual)"),
    )
    return (
        f"<p>Across {count_cited} weather-year scenarios, annual demand runs from "
        f"{cite_extreme('lowest-demand', lowest, 'min', 'ASC')} to "
        f"{cite_extreme('highest-demand', highest, 'max', 'DESC')}, a spread of {spread_cited} MMcf.</p>"
    )


# Scores a backtest may carry beyond the contract's columns.
KNOWN_WEATHER_MASE = "mase_known_weather"
MONTH_AHEAD_MAPE = "month_ahead_mape"
MONTH_AHEAD_BIAS = "month_ahead_bias"


def _month_ahead(book: ClaimBook, scope: Scope, backtest: pd.DataFrame, champion: str, naive: str | None) -> str:
    """The error against published monthly totals. It is one score per model, repeated on each horizon row."""
    if MONTH_AHEAD_MAPE not in backtest:
        return ""

    def cite(model: str) -> str:
        value = float(backtest.loc[backtest["model"] == model, MONTH_AHEAD_MAPE].mean())
        return book.cite_artifact(
            scope, percent(value), text=f"{model}: mean month-ahead percentage error: {value:.4f}", value=value,
            sql=scope.select(f"avg({MONTH_AHEAD_MAPE})", "art_forecast_backtest", f"model = {sql_literal(model)}"),
        )

    against = f", against {cite(naive)} for the seasonal naive forecast" if naive not in (None, champion) else ""
    return (
        "<p>Forecasting each month ahead and comparing with the published EIA monthly total, the champion is "
        f"off by {cite(champion)} on average{against}{_month_ahead_bias(book, scope, backtest, champion)}.</p>"
    )


def _month_ahead_bias(book: ClaimBook, scope: Scope, backtest: pd.DataFrame, champion: str) -> str:
    """The clause giving the champion's signed error; empty for a run without the score."""
    if MONTH_AHEAD_BIAS not in backtest:
        return ""
    value = float(backtest.loc[backtest["model"] == champion, MONTH_AHEAD_BIAS].mean())
    if pd.isna(value):
        return ""
    cited = book.cite_artifact(
        scope, signed_percent(value), text=f"{champion}: mean signed month-ahead error: {value:.4f}", value=value,
        sql=scope.select(f"avg({MONTH_AHEAD_BIAS})", "art_forecast_backtest", f"model = {sql_literal(champion)}"),
    )
    return f"; keeping the sign, its error averages {cited}, where positive means over-forecast"


def forecast_section(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    forecast = arts.forecast
    scope = Scope(ctx.run_id, forecast)
    backtest = forecast.backtest
    champion_cited = book.cite_artifact(
        scope, forecast.champion, text=f"Champion forecast model: {forecast.champion}", value=forecast.champion,
        sql=champion_sql(scope), recomputes=True,
    )
    naive = _seasonal_naive(backtest)
    horizons = sorted(int(h) for h in backtest.loc[backtest["model"] == forecast.champion, "horizon_days"].unique())
    rows = []
    for horizon in horizons:
        champion_mase = _backtest_cell(book, scope, backtest, forecast.champion, horizon, "mase", as_percent=False)
        if naive is None:
            naive_mase, beats = "no naive model in backtest", tag("unknown")
        else:
            naive_mase = _backtest_cell(book, scope, backtest, naive, horizon, "mase", as_percent=False)
            champion_value = backtest[(backtest["model"] == forecast.champion) & (backtest["horizon_days"] == horizon)]
            naive_value = backtest[(backtest["model"] == naive) & (backtest["horizon_days"] == horizon)]
            if naive_value.empty:
                beats = tag("unknown")
            else:
                gap = float(naive_value["mase"].mean() - champion_value["mase"].mean())
                beats = tag("Y", "Yes") if gap > 0 else tag("P", "Tie") if gap == 0 else tag("N", "No")
        coverage = _backtest_cell(book, scope, backtest, forecast.champion, horizon, "coverage_80", as_percent=True)
        row = [str(horizon), champion_mase, naive_mase, beats, coverage]
        if KNOWN_WEATHER_MASE in backtest:
            row.append(_backtest_cell(
                book, scope, backtest, forecast.champion, horizon, KNOWN_WEATHER_MASE, as_percent=False,
            ))
        rows.append(row)
    headers = ["Horizon (days)", "Champion MASE", "Seasonal naive MASE", "Beats naive", "Coverage of the 80% interval"]
    if KNOWN_WEATHER_MASE in backtest:
        headers.append("Champion MASE given actual weather (diagnostic)")
    backtest_html = (
        table("Backtest of the champion model", headers, rows, numeric=frozenset({0, 1, 2, 4, 5}),
              centered=frozenset({3}))
        if rows else "<p>The backtest holds no rows for the champion.</p>"
    )
    psi = float(forecast.drift_psi)
    psi_cited = book.cite_artifact(
        scope, f"{psi:.3f}",
        text=(
            "Population stability index of the latest complete heating season's heating degree days "
            f"against earlier heating seasons: {psi:.4f}"
        ),
        value=psi, sql=scope.select("any_value(drift_psi)", "art_forecast_backtest"),
    )
    band = "small" if psi < DRIFT_SMALL else "moderate" if psi < DRIFT_LARGE else "large"
    return f"""<h2 id="forecast">Forecast</h2>
<p>The champion model is {champion_cited}, chosen by backtest: a more complex model takes over only when it cuts
the mean error by {percent(MIN_RELATIVE_IMPROVEMENT)} and its 80% intervals contain at least
{percent(MIN_INTERVAL_COVERAGE)} of actual values. MASE is the error divided by the
error, on the training data, of repeating the value of one week before. Lower is better. A champion value below the
seasonal naive value means the model beats repeating the latest known week.
Each forecast sees send-out only through the last month end on or before the
day it is made, and weather known up to that day. A score given the actual weather of the target days is a diagnostic
and plays no part in choosing the champion.</p>
{backtest_html}
{_month_ahead(book, scope, backtest, forecast.champion, naive)}
<p>Drift of the latest complete heating season's heating degree days (a measure of how cold it was) against
earlier heating seasons, as a population stability index (higher means a bigger shift): {psi_cited}.</p>
{analysis(f"The drift is {band} by the usual bands for this index.")}
<h3>Spread of the demand scenarios</h3>
{_scenario_spread(arts, ctx, book)}"""


# --- Last year's revenue variance ---------------------------------------------------------------------

EFFECTS = (
    ("weather_effect_musd", "Weather"),
    ("volume_effect_musd", "Volume"),
    ("mix_effect_musd", "Mix"),
    ("price_effect_musd", "Price"),
    ("total_variance_musd", "Total variance"),
)


def variance_section(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    frame = arts.variance.frame
    scope = Scope(ctx.run_id, arts.variance)
    rows = []
    totals = {}
    for column, title in EFFECTS:
        total = float(frame[column].sum())
        totals[column] = total
        cited = book.cite_artifact(
            scope, f"{'+' if total >= 0 else '-'}{musd(abs(total))}",
            text=f"Revenue variance, {title.lower()} effect over the year, in $M: {total:.2f}", value=total,
            recomputes=True, sql=scope.select(f"coalesce(sum({column}), 0)", "art_revenue_variance"),
        )
        rows.append([esc(title), cited])
    months_cited = book.cite_artifact(
        scope, str(len(frame)), text=f"Months in the revenue variance report: {len(frame)}", value=len(frame),
        recomputes=True, sql=scope.select("count(*)", "art_revenue_variance"),
    )
    effects_table = table(
        "Revenue variance by cause", ["Effect", "Revenue versus forecast"], rows, numeric=frozenset({1}),
    )
    drivers = {c: abs(v) for c, v in totals.items() if c != "total_variance_musd"}
    biggest = max(drivers, key=lambda c: drivers[c]) if frame.shape[0] else None
    sentence = (
        f"The {dict(EFFECTS)[biggest].lower()} effect is the largest of the four." if biggest else
        "There are no months to explain."
    )
    return f"""<h2 id="variance">Last year's revenue variance</h2>
<p>Revenue against forecast over {months_cited} months, split into the part due to weather, volume, customer mix
and price. Positive means revenue came in above forecast.</p>
{effects_table}
{analysis(sentence)}"""


# --- Model quality ------------------------------------------------------------------------------------


def _metric_table(
    book: ClaimBook, scope: Scope, frame: pd.DataFrame, key: str, sql_table: str, metrics: tuple[tuple[str, str], ...],
    *, caption: str,
) -> str:
    rows = []
    for _, row in frame.iterrows():
        name = str(row[key])
        cells = [esc(name)]
        for column, title in metrics:
            value = float(row[column])
            cells.append(book.cite_artifact(
                scope, f"{value:.3f}", text=f"{name}: {title} {value:.4f}", value=value,
                sql=scope.select(f"avg({column})", sql_table, f"{key} = {sql_literal(name)}"),
            ))
        rows.append(cells)
    return table(
        caption, ["Model", *(title for _, title in metrics)], rows,
        numeric=frozenset(range(1, len(metrics) + 1)),
    )


def _versus_baseline(
    frame: pd.DataFrame, key: str, baseline_word: str, column: str, noun: str, measure: str,
) -> str:
    names = frame[key].astype(str)
    is_baseline = names.str.lower().str.contains(baseline_word)
    if not is_baseline.any() or is_baseline.all():
        return f"There is no {baseline_word} baseline to compare against."
    baseline = float(frame.loc[is_baseline, column].max())
    challengers = frame[~is_baseline]
    best = challengers.loc[challengers[column].idxmax()]
    verdict = "above" if float(best[column]) > baseline else "not above"
    return f"The best {noun} ({best[key]}) is {verdict} the {baseline_word} baseline on {measure}."


def _default_embedder_versus_baselines(metrics: pd.DataFrame) -> str:
    """Every embedder but the one that classifies the photos is a baseline it has to beat."""
    default = HandcraftedEmbedder.name
    is_default = metrics["embedder"] == default
    if not is_default.any() or is_default.all():
        return "There is no simpler embedder to compare the default against."
    baselines = metrics[~is_default]
    best = baselines.loc[baselines["recall_at_1"].idxmax()]
    wins = float(metrics.loc[is_default, "recall_at_1"].max()) > float(best["recall_at_1"])
    verdict = "above" if wins else "not above"
    return f"The default embedder ({default}) is {verdict} the best simpler baseline ({best['embedder']}) on Recall@1."


def quality_section(arts: BriefArtifacts, ctx: BriefContext, book: ClaimBook) -> str:
    recommender = arts.recommendations
    recommender_table = _metric_table(
        book, Scope(ctx.run_id, recommender), recommender.metrics, "model", "art_recsys_metrics",
        (("recall_at_10", "Recall@10"), ("ndcg_at_10", "NDCG@10"), ("mrr", "MRR"), ("coverage", "Coverage")),
        caption="Scores of the program recommenders",
    )
    search = arts.findings
    search_table = _metric_table(
        book, Scope(ctx.run_id, search), search.metrics, "embedder", "art_inspection_metrics",
        (("recall_at_1", "Recall@1"), ("mean_ap", "Mean AP")),
        caption="Scores of the inspection search embedders",
    )
    recommender_line = _versus_baseline(
        recommender.metrics, "model", "popular", "recall_at_10", "ranker", "Recall@10",
    )
    search_line = _default_embedder_versus_baselines(search.metrics)
    return f"""<h2 id="quality">Model quality</h2>
<div class="note"><p>{esc(SYNTHETIC_NOTE)}</p></div>
<p>All scores run from 0 to 1 and higher is better. Recall@k measures how often the right answers appear in the
first k results. NDCG@10, MRR and mean AP also reward putting right answers near the top. Coverage is the share of
all offers that appear in at least one customer's top 10.</p>
<h3>Program recommender against popularity</h3>
{recommender_table}
{analysis(recommender_line)}
<h3>Inspection search against simpler embedders</h3>
<p>An embedder turns a photo into numbers so that similar photos can be found.</p>
{search_table}
{analysis(search_line)}"""
