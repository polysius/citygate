"""Live exercises: choice questions written at session start from the latest run's artifact tables.

A generator reads one run's tables and returns a ChoiceExercise, or None when the data cannot support a
fair question (a table is missing, or two answers tie for first). The curriculum names generators; the
registry below maps each name to its function.
"""

from __future__ import annotations

from collections.abc import Callable

import duckdb
import pandas as pd

from citygate.academy.curriculum import ChoiceExercise, Exercise, LiveExercise, PlayableExercise
from citygate.academy.random import hash_string, seeded_random, shuffled
from citygate.core.warehouse import Warehouse
from citygate.decision.capacity_bound import AT_BOUND_TOLERANCE, summarise_capacity_bound
from citygate.decision.planning import MEAN_WEATHER, OPTIMISED, PERFECT_WEATHER, sites_by_value
from citygate.report.fmt import served_percent
from citygate.report.sections_flood import NO_VALUE_MUSD, storm_is_certain
from citygate.report.sections_plan import SERVICE_TARGET

LiveGenerator = Callable[[Warehouse], ChoiceExercise | None]
GENERATORS: dict[str, LiveGenerator] = {}
MAX_OPTIONS = 4


def generator(name: str) -> Callable[[LiveGenerator], LiveGenerator]:
    def register(function: LiveGenerator) -> LiveGenerator:
        GENERATORS[name] = function
        return function

    return register


def resolve_live(exercises: list[Exercise] | tuple[Exercise, ...], warehouse: Warehouse) -> list[PlayableExercise]:
    """The exercises with each live one replaced by its generated question, or dropped when it cannot be built.

    The generated question keeps the curriculum entry's id and concepts, so review scores and retries
    work as for any other exercise.
    """
    playable: list[PlayableExercise] = []
    for exercise in exercises:
        if not isinstance(exercise, LiveExercise):
            playable.append(exercise)
            continue
        built = _try_generate(exercise.generator, warehouse)
        if built is not None:
            playable.append(built.model_copy(update={"id": exercise.id, "concepts": exercise.concepts}))
    return playable


def _try_generate(name: str, warehouse: Warehouse) -> ChoiceExercise | None:
    """A generator's question, or None when the tables hold data it cannot make a fair question from.

    Artifact tables are written by other modules. A malformed one (a repeated month, a missing column) must cost
    the learner one question, not the whole lesson.
    """
    try:
        return GENERATORS[name](warehouse)
    except (ValueError, KeyError, TypeError, duckdb.Error):
        return None


# --- reading the latest run ---------------------------------------------------------------------


def latest_run_rows(warehouse: Warehouse, table: str) -> pd.DataFrame | None:
    """Rows of an artifact table from the newest run that wrote to it; None when there are none."""
    if not (warehouse.has_table("runs") and warehouse.has_table(table)):
        return None
    frame = warehouse.query(
        f'SELECT t.* FROM "{table}" t WHERE t.run_id = ('
        f'SELECT r.run_id FROM runs r WHERE r.run_id IN (SELECT DISTINCT run_id FROM "{table}") '
        "ORDER BY r.started_at DESC, r.run_id DESC LIMIT 1)"
    )
    return frame if not frame.empty else None


def _question(name: str, prompt: str, correct: str, others: list[str], explain: str) -> ChoiceExercise:
    """A choice with the right option at a position that is shuffled but repeatable for the same data."""
    options = shuffled([correct, *others[: MAX_OPTIONS - 1]], seeded_random(hash_string(f"{name}:{correct}")))
    return ChoiceExercise(
        type="choice", id=f"live:{name}", prompt=prompt, explain=explain,
        concepts=(name,), options=tuple(options), answer=options.index(correct),
    )


def _single_leader(ranked: pd.Series) -> bool:
    """True when the top value is held by exactly one entry, so the question has one right answer."""
    return len(ranked) >= 2 and ranked.iloc[0] != ranked.iloc[1]


def _month_label(value: object) -> str:
    return pd.Timestamp(value).strftime("%B %Y")


# --- generators ---------------------------------------------------------------------------------


@generator("peak_nomination_month")
def peak_nomination_month(warehouse: Warehouse) -> ChoiceExercise | None:
    plan = latest_run_rows(warehouse, "art_supply_plan")
    if plan is None:
        return None
    ranked = plan.dropna(subset=["nomination_mmcf"]).sort_values(["nomination_mmcf", "month"], ascending=[False, True])
    if not _single_leader(ranked["nomination_mmcf"]):
        return None
    labels = [_month_label(m) for m in ranked["month"]]
    peak = ranked.iloc[0]["nomination_mmcf"]
    return _question(
        "peak_nomination_month",
        "In the latest supply plan, which month has the highest pipeline nomination?",
        labels[0], labels[1:],
        f"{labels[0]} is nominated at {peak:,.0f} MMcf, the most of any plan month.",
    )


@generator("peak_storage_draw_month")
def peak_storage_draw_month(warehouse: Warehouse) -> ChoiceExercise | None:
    plan = latest_run_rows(warehouse, "art_supply_plan")
    # Runs made before the plan stored expected flows lack the column, or hold nulls.
    if plan is None or "expected_storage_withdrawn_mmcf" not in plan:
        return None
    # Rounded as shown, so months that differ only by solver noise count as a tie.
    draws = plan.assign(drawn=plan["expected_storage_withdrawn_mmcf"].round()).dropna(subset=["drawn"])
    ranked = draws.sort_values(["drawn", "month"], ascending=[False, True])
    # A plan that draws nothing has no month to ask about.
    if not _single_leader(ranked["drawn"]) or ranked.iloc[0]["drawn"] <= 0:
        return None
    labels = [_month_label(m) for m in ranked["month"]]
    top = ranked.iloc[0]
    return _question(
        "peak_storage_draw_month",
        "In the latest supply plan, in which month does it expect to draw most from storage?",
        labels[0], labels[1:],
        f"In {labels[0]} the plan expects to draw {top['drawn']:,.0f} MMcf from storage, against a nomination of "
        f"{top['nomination_mmcf']:,.0f} MMcf that month. The nomination is fixed before the weather is known. The "
        "draw is an average over the fitted weather years and storm-surge states, so one winter can need more or "
        "less.",
    )


OUT_OF_SAMPLE_SUFFIX = "_out_of_sample"  # how the supply plan names its held-out scores
COST_DECIMALS = 1  # of $M, as shown in the explanation


@generator("cheapest_strategy")
def cheapest_strategy(warehouse: Warehouse) -> ChoiceExercise | None:
    strategies = latest_run_rows(warehouse, "art_plan_strategies")
    if strategies is None:
        return None
    # The optimised plan beats any fixed plan on the weather years it was fitted to, so ask about the
    # years it was not fitted to whenever the run scored them. Older runs have in-sample rows only.
    held_out = strategies["strategy"].str.endswith(OUT_OF_SAMPLE_SUFFIX)
    if held_out.any():
        strategies = strategies[held_out]
        strategies = strategies.assign(strategy=strategies["strategy"].str.removesuffix(OUT_OF_SAMPLE_SUFFIX))
        prompt = "Scored on weather years it was not fitted to, which supply strategy has the lowest expected cost?"
    else:
        prompt = "Which supply strategy has the lowest expected cost over the weather scenarios?"
    ranked = strategies.dropna(subset=["expected_cost_musd"]).sort_values(["expected_cost_musd", "strategy"])
    # Two strategies that do the same thing can differ by solver noise, which the learner could not tell apart.
    if not _single_leader(ranked["expected_cost_musd"].round(COST_DECIMALS)):
        return None
    names = list(ranked["strategy"])
    cost = ranked.iloc[0]["expected_cost_musd"]
    return _question(
        "cheapest_strategy", prompt, names[0], names[1:],
        f"{names[0]} costs {cost:,.{COST_DECIMALS}f} $M in expectation, less than each other strategy compared.",
    )


@generator("surge_capacity_loss_chance")
def surge_capacity_loss_chance(warehouse: Warehouse) -> ChoiceExercise | None:
    rows = latest_run_rows(warehouse, "art_capacity_surge_states")
    if rows is None:
        return None
    rows = rows.assign(loses=rows[["pipeline_lost", "peaking_lost", "storage_lost"]].max(axis=1) > 0)
    states = rows.groupby("surge_m").agg(probability=("probability", "first"), loses=("loses", "any"))
    chance = states.loc[states["loses"], "probability"].sum()
    any_surge = states.loc[states.index > 0, "probability"].sum()
    correct = f"{chance:.1%}"
    # A loss that cannot happen, or is certain, leaves nothing to work out.
    if correct in ("0.0%", "100.0%"):
        return None
    # The tempting mistakes: counting every surge, the chance of no loss, and only the rarest surge.
    mistakes = (any_surge, 1 - chance, states.loc[states["probability"] > 0, "probability"].min())
    others = [label for label in dict.fromkeys(f"{m:.1%}" for m in mistakes) if label != correct]
    if not others:
        return None
    return _question(
        "surge_capacity_loss_chance",
        "In the latest run's surge states, what is the chance that a storm surge takes any supply capacity away?",
        correct, others,
        f"The states that lose capacity have a {correct} chance together. "
        f"A surge of any height has {any_surge:.1%}, but a surge that floods no supply site costs nothing.",
    )


@generator("worst_case_cause")
def worst_case_cause(warehouse: Warehouse) -> ChoiceExercise | None:
    surges = latest_run_rows(warehouse, "art_plan_surge_outcomes")
    if surges is None:
        return None
    bound = summarise_capacity_bound(surges, SERVICE_TARGET)  # None for a run without the ceilings
    lowest = float(surges["served_fraction"].min())
    # With every case served in full there is no shortfall to explain.
    if bound is None or lowest >= 1 - AT_BOUND_TOLERANCE:
        return None
    capacity = "A capacity limit: even ignoring cost, no commitment could raise the worst case"
    planning = "A planning choice: in that case a different commitment could serve more"
    correct, wrong = (capacity, planning) if bound.is_reached_by(lowest) else (planning, capacity)
    served = served_percent(lowest, SERVICE_TARGET)
    ceiling = served_percent(bound.lowest_served_fraction, SERVICE_TARGET)
    return _question(
        "worst_case_cause",
        f"In the latest run, the optimised plan serves {served} of demand in its worst weather year and storm surge. "
        "Going by the capacity ceiling the run stored, what holds it there?",
        correct,
        [wrong, "A rounding effect: the plan in fact serves all demand in every case"],
        f"The lowest capacity ceiling of any weather year and surge is {ceiling}, against the plan's {served}.",
    )


@generator("protection_lower_bound")
def protection_lower_bound(warehouse: Warehouse) -> ChoiceExercise | None:
    protection = latest_run_rows(warehouse, "art_site_protection")
    if protection is None:
        return None
    sites = sites_by_value(protection).dropna(subset=["value_musd"])
    # With no flooded site, or one whose protection saves nothing, there is no value to ask about.
    if sites.empty or sites.iloc[0]["value_musd"] < NO_VALUE_MUSD:
        return None
    top = sites.iloc[0]
    value = f"${top['value_musd']:,.2f}M"
    surge_states = latest_run_rows(warehouse, "art_capacity_surge_states")
    rests_on = (
        "The storm is certain in this run."
        if surge_states is not None and storm_is_certain(surge_states)
        else "The saving holds under surge probabilities the twin assumes."
    )
    return _question(
        "protection_lower_bound",
        f"In the latest run, protecting {top['asset_id']} from flood saves {value} of expected plan cost a year. "
        "Why may that understate what the protection is worth?",
        "Unserved gas costs the filed penalty only, and repair costs and safety are left out",
        [
            "The site is counted as out of service for the whole plan year",
            "The saving counts the worst weather year alone, not the expected cost",
            "The plan cannot change its commitments once the site is protected",
        ],
        f"The {value} is what the plan saves when solved again with {top['asset_id']} protected. {rests_on} Harm "
        "the plan does not price would add to what protection is worth. The plan also sees each weather year's "
        "demand in advance, which could bias the saving either way.",
    )


@generator("average_winter_cost")
def average_winter_cost(warehouse: Warehouse) -> ChoiceExercise | None:
    compared = latest_run_rows(warehouse, "art_weather_information")
    if compared is None:
        return None
    # Rounded first, so the learner's subtraction of the figures shown gives the answer exactly.
    cost = compared.set_index("plan")["expected_cost_musd"].round(COST_DECIMALS)
    optimised, average, foresight = (float(cost[name]) for name in (OPTIMISED, MEAN_WEATHER, PERFECT_WEATHER))

    def millions(value: float) -> str:
        return f"${value:,.{COST_DECIMALS}f}M"

    correct = millions(average - optimised)
    # With no saving to show, there is nothing to ask about.
    if average - optimised < 10**-COST_DECIMALS / 2:
        return None
    # The tempting mistakes: the value of foresight instead, and measuring from foresight.
    mistakes = (optimised - foresight, average - foresight)
    others = [label for label in dict.fromkeys(millions(m) for m in mistakes) if label != correct]
    return _question(
        "average_winter_cost",
        f"In the latest run, the optimised plan is expected to cost {millions(optimised)} a year, a plan made for "
        f"an average winter {millions(average)}, and planning with each weather year known in advance "
        f"{millions(foresight)}. What does planning against every weather year save over planning for an average "
        "winter?",
        correct, others,
        f"{millions(average)} less {millions(optimised)} is {correct}. Both plans are costed on the weather years "
        "the optimised plan was fitted to, which favours it.",
    )


@generator("moved_overhaul")
def moved_overhaul(warehouse: Warehouse) -> ChoiceExercise | None:
    schedule = latest_run_rows(warehouse, "art_maintenance_schedule")
    if schedule is None:
        return None
    months = schedule[["earliest_month", "latest_month", "rule_month", "chosen_month"]].apply(pd.to_datetime)
    schedule = schedule.assign(**months, days_moved=(months["rule_month"] - months["chosen_month"]).abs())
    moved = schedule[schedule["chosen_month"] != schedule["rule_month"]]
    if moved.empty:
        return None
    # The question names the turbine, so any moved job has one answer; take the one moved furthest.
    job = moved.sort_values(["days_moved", "asset_id"], ascending=[False, True]).iloc[0]
    window = pd.date_range(job["earliest_month"], job["latest_month"], freq="MS")
    # The usual month is the tempting wrong answer, so it always makes the options.
    others = [job["rule_month"], *(m for m in window if m not in (job["rule_month"], job["chosen_month"]))]
    chosen, usual = _month_label(job["chosen_month"]), _month_label(job["rule_month"])
    return _question(
        "moved_overhaul",
        f"The usual rule puts the overhaul of {job['asset_id']} in {usual}. "
        "Which month did the latest supply plan choose instead?",
        chosen, [_month_label(m) for m in others],
        f"The plan moved {job['asset_id']} from {usual} to {chosen}, inside its window, "
        "as part of the cheapest plan the solver found.",
    )


def _lost_by_asset(warehouse: Warehouse) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """(rows, totals) of the latest derate table. Totals hold each asset's lost months, most first.

    The table has one row per asset, month and reason, and ``lost_fraction`` is the share of that month the
    asset was down. An asset's loss is therefore the sum over its rows, in months of service.
    """
    derates = latest_run_rows(warehouse, "art_capacity_derates")
    if derates is None:
        return None
    rows = derates.dropna(subset=["lost_fraction"])
    totals = rows.groupby("asset_id", as_index=False)["lost_fraction"].sum()
    totals = totals.sort_values(["lost_fraction", "asset_id"], ascending=[False, True]).reset_index(drop=True)
    return rows, totals


def _main_reason(rows: pd.DataFrame, asset_id: str) -> str | None:
    """The reason that costs the asset the most months, or None when two reasons tie."""
    by_reason = rows[rows["asset_id"] == asset_id].groupby("reason")["lost_fraction"].sum()
    ranked = by_reason.sort_values(ascending=False, kind="stable")
    if len(ranked) > 1 and ranked.iloc[0] == ranked.iloc[1]:
        return None
    return str(ranked.index[0])


@generator("most_derated_asset")
def most_derated_asset(warehouse: Warehouse) -> ChoiceExercise | None:
    found = _lost_by_asset(warehouse)
    if found is None or not _single_leader(found[1]["lost_fraction"]):
        return None
    rows, totals = found
    top = totals.iloc[0]
    return _question(
        "most_derated_asset",
        "In the latest run's derate table, which asset lost the most service, adding up every month and reason? "
        "(Overhauls the supply plan could move are not in it.)",
        str(top["asset_id"]), [str(a) for a in totals["asset_id"].iloc[1:]],
        f"{top['asset_id']} lost {top['lost_fraction']:.2f} months of service in total, "
        f"mostly to {_main_reason(rows, top['asset_id'])}.",
    )


@generator("derate_reason")
def derate_reason(warehouse: Warehouse) -> ChoiceExercise | None:
    found = _lost_by_asset(warehouse)
    if found is None or not _single_leader(found[1]["lost_fraction"]):
        return None
    rows, totals = found
    asset = str(totals.iloc[0]["asset_id"])
    reason = _main_reason(rows, asset)
    others = [str(r) for r in rows["reason"].drop_duplicates() if r != reason]
    if reason is None or not others:
        return None
    return _question(
        "derate_reason",
        f"{asset} lost the most service in the latest run's derate table. Which reason cost it the most months?",
        reason, others,
        f"'{reason}' accounts for more of {asset}'s lost months than any other reason in the derate table.",
    )


@generator("backtest_winner")
def backtest_winner(warehouse: Warehouse) -> ChoiceExercise | None:
    backtest = latest_run_rows(warehouse, "art_forecast_backtest")
    if backtest is None:
        return None
    mase = backtest.groupby("model")["mase"].mean().dropna().reset_index().sort_values(["mase", "model"])
    if not _single_leader(mase["mase"]):
        return None
    models = list(mase["model"])
    return _question(
        "backtest_winner",
        "Which forecast model has the lowest mean MASE in the latest backtest?",
        models[0], models[1:],
        f"{models[0]} averages a MASE of {mase.iloc[0]['mase']:.3f} across horizons, below every other model.",
    )


@generator("champion_month_ahead_bias")
def champion_month_ahead_bias(warehouse: Warehouse) -> ChoiceExercise | None:
    points = latest_run_rows(warehouse, "art_forecast_points")
    backtest = latest_run_rows(warehouse, "art_forecast_backtest")
    # Runs made before the score existed lack the column, or hold nulls where the warehouse added it later.
    if points is None or backtest is None or "month_ahead_bias" not in backtest:
        return None
    champion = str(points["model"].iloc[0])
    scores = backtest[backtest["model"] == champion].dropna(subset=["month_ahead_bias", "month_ahead_mape"])
    if scores.empty:
        return None
    # The month-ahead scores are per model, repeated on every horizon's row.
    bias = float(scores["month_ahead_bias"].iloc[0])
    if round(bias, 3) == 0:  # shows as 0.0%, so neither direction is a fair answer
        return None
    high, low = "It forecasts months too high", "It forecasts months too low"
    correct, wrong = (high, low) if bias > 0 else (low, high)
    return _question(
        "champion_month_ahead_bias",
        f"In the latest backtest, which way does the champion, {champion}, lean when it forecasts a month ahead?",
        correct,
        [wrong, "Neither: its high and low months cancel out"],
        f"Its month-ahead bias is {bias:+.1%}, where positive means too high. "
        f"Its MAPE, {scores['month_ahead_mape'].iloc[0]:.1%}, gives the size of a typical miss without the direction.",
    )


@generator("top_ranked_offer")
def top_ranked_offer(warehouse: Warehouse) -> ChoiceExercise | None:
    recommendations = latest_run_rows(warehouse, "art_recommendations")
    if recommendations is None:
        return None
    # Offers that are never ranked first still count, with zero customers, so they can serve as wrong options.
    first_counts = recommendations[recommendations["rank"] == 1].groupby("offer_id").size()
    counts = first_counts.reindex(recommendations["offer_id"].drop_duplicates(), fill_value=0)
    counts = counts.rename("customers").reset_index().sort_values(["customers", "offer_id"], ascending=[False, True])
    if not _single_leader(counts["customers"]):
        return None
    offers = list(counts["offer_id"])
    return _question(
        "top_ranked_offer",
        "Which offer is ranked first for the most customers in the latest run?",
        offers[0], offers[1:],
        f"{offers[0]} is the first recommendation for {counts.iloc[0]['customers']} customers, the most of any offer.",
    )
