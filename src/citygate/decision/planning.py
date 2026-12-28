"""Turn the upstream artifacts into the inputs of the supply optimiser, and its answer into a SupplyPlan.

Everything here is a pure function of artifacts and frames. The node adapter in nodes.py
reads the warehouse and calls these.

The plan is compared with the rule of thumb, which buys the forecast plus a reserve and does every
overhaul on its usual date. When there are overhauls to place, a third strategy optimises everything
else but keeps those usual dates, so the gap to the optimised plan is what moving them is worth.

The optimised plan is fitted to the same weather years it is costed on, so it cannot lose to a
fixed plan there. The out-of-sample rows test it fairly: the weather years are dealt into folds,
every strategy is planned without one fold and costed on it, and every year is held out once. The
overhaul months chosen on the training years are kept on the held-out years.
ASSUMPTION: only the commitments are refitted. Prices, capacities and the demand model that
turned weather years into scenarios are the same in every fold.

Runs fitted to different weather windows, or to trended years, are judged on different weather, so each fitted
strategy's commitments are also costed on the default window as recorded (ScenarioSet.reference).

With flood risk the scenarios are weather year x storm-surge state (see SupplyAssumptions.surge_states).
Before the storm month a plan adjusts alike in every surge state, when costed on held-out years too.
The folds still split by weather year, and every figure is the probability-weighted mean over the surges.
The in-sample strategies are also fitted without any flood, and the difference in cost is the risk premium.

The optimised plan is also re-solved with each flooded site protected (see value_site_protection), re-solved
again so that every case meets the service target (see value_service_target), and set
beside a plan made for the mean weather and beside plans that know each weather year in advance (see
value_weather_information).
"""

from dataclasses import dataclass, replace
from datetime import date

import numpy as np
import pandas as pd

from citygate.core.contracts import (
    EVERY_SITE,
    MONTHS_PER_PLAN,
    NO_SITE,
    RESOURCES,
    Capacity,
    DemandAdjustment,
    ScenarioSet,
    SupplyPlan,
    SupplyTerms,
)
from citygate.decision.capacity_bound import (
    AT_BOUND_TOLERANCE,
    capacity_bound,
    lowest_ceiling_served_fraction,
)
from citygate.decision.maintenance import OverhaulJob, maintenance_schedule, overhaul_jobs
from citygate.decision.optimisation import (
    Commitments,
    Outcome,
    ServiceFloorError,
    SolvedPlan,
    SolveStoppedError,
    SupplyAssumptions,
    SurgeSupply,
    perfect_hindsight_outcome,
    rule_of_thumb_commitments,
    solve_supply_plan,
)

# R2: the share of demand to serve in every weather year the plan is fitted to, under every storm surge.
SERVICE_TARGET = 0.98

# What value_service_target found for one capacity.
TARGET_MET = "met"
CEILING_SHORT = "ceiling_short"  # some case cannot be served that far, whatever is committed
NO_PLAN_MEETS = "infeasible"  # each case could be on its own, but no one set of commitments serves them all
UNDECIDED = "solver could not tell"  # the time limit ran out with neither a plan nor a proof

PRICE_YEARS = 3
OPTIMISED = "optimised"
RULE_OF_THUMB = "rule_of_thumb"
OPTIMISED_FIXED_MAINTENANCE = "optimised_fixed_maintenance"
OUT_OF_SAMPLE_SUFFIX = "_out_of_sample"
OPTIMISED_OUT_OF_SAMPLE = OPTIMISED + OUT_OF_SAMPLE_SUFFIX
RULE_OF_THUMB_OUT_OF_SAMPLE = RULE_OF_THUMB + OUT_OF_SAMPLE_SUFFIX
OPTIMISED_FIXED_MAINTENANCE_OUT_OF_SAMPLE = OPTIMISED_FIXED_MAINTENANCE + OUT_OF_SAMPLE_SUFFIX
MEAN_WEATHER = "mean_weather"
PERFECT_WEATHER = "perfect_weather_foresight"

# Each fold costs one more mixed integer solve, so this trades run time for training years.
HOLDOUT_FOLDS = 10

# Nominations closer than this are solver noise, not a commitment that flood risk moved.
FLOOD_MOVE_TOLERANCE_MMCF = 0.5

# The filing states fees, the peaking price multiple, the standby fee, the penalty and the resale
# fraction. It does not state these operating limits, so they keep forecast-to-decision's defaults.
_OPERATING_LIMITS = SupplyAssumptions(0.0, 0.0, 0.0)


def citygate_prices_for_plan(gas_monthly: pd.DataFrame, months: tuple[date, ...]) -> np.ndarray:
    """The citygate price ($/Mcf) for each plan month.

    ASSUMPTION: next year's price for a calendar month is the mean of that calendar month over the
    last three complete calendar years of history. A year is complete when it has a price for all
    twelve months. This is a stand-in for a price forecast, not a forecast: it carries no trend
    and no information about the plan year's own market.
    """
    prices = gas_monthly.dropna(subset=["citygate_price"]).copy()
    prices["month"] = pd.to_datetime(prices["month"])
    prices["year"] = prices["month"].dt.year
    complete_years = prices.groupby("year")["month"].nunique().loc[lambda n: n == MONTHS_PER_PLAN].index
    if len(complete_years) < PRICE_YEARS:
        raise ValueError(f"Need {PRICE_YEARS} complete years of citygate prices, found {len(complete_years)}")
    recent = prices[prices["year"].isin(complete_years[-PRICE_YEARS:])]
    by_calendar_month = recent.groupby(recent["month"].dt.month)["citygate_price"].mean()
    return np.array([by_calendar_month[m.month] for m in months])


def adjusted_demand(scenarios: ScenarioSet, adjustment: DemandAdjustment) -> np.ndarray:
    """Scenario demand (scenarios x 12) less the efficiency programs' residential reduction, never below zero."""
    return np.maximum(scenarios.total_mmcf - adjustment.residential_reduction_mmcf, 0.0)


def assumptions_from_terms(terms: SupplyTerms, capacity: Capacity) -> SupplyAssumptions:
    """The filed contract sizes, the share of them available each month, and the filed prices and fees."""
    surge_states = tuple(
        SurgeSupply(
            state.surge_m,
            state.probability,
            pipeline_capacity=terms["pipeline_capacity_mmcf"] * state.capacity.pipeline,
            storage_capacity=terms["storage_capacity_mmcf"] * state.capacity.storage,
            peaking_capacity=terms["peaking_capacity_mmcf"] * state.capacity.peaking,
        )
        for state in capacity.surge_states
    )
    surge_known_month = capacity.months.index(capacity.risk_month) if capacity.surge_states else None
    return SupplyAssumptions(
        surge_states=surge_states,
        surge_known_month=surge_known_month,
        maintenance=overhaul_jobs(capacity, terms["pipeline_capacity_mmcf"]),
        pipeline_capacity=terms["pipeline_capacity_mmcf"] * capacity.pipeline,
        storage_capacity=terms["storage_capacity_mmcf"] * capacity.storage,
        peaking_capacity=terms["peaking_capacity_mmcf"] * capacity.peaking,
        contracted_pipeline_capacity=terms["pipeline_capacity_mmcf"],
        contracted_storage_capacity=terms["storage_capacity_mmcf"],
        pipeline_min_take_fraction=terms["pipeline_min_take_fraction"],
        storage_start_fraction=_OPERATING_LIMITS.storage_start_fraction,
        storage_injection_limit_fraction=_OPERATING_LIMITS.storage_injection_limit_fraction,
        storage_withdrawal_limit_fraction=_OPERATING_LIMITS.storage_withdrawal_limit_fraction,
        storage_injection_fee=terms["storage_injection_fee_per_mcf"],
        storage_withdrawal_fee=terms["storage_withdrawal_fee_per_mcf"],
        peaking_price_multiple=terms["peaking_price_multiple"],
        peaking_standby_fee_musd=terms["peaking_standby_fee_musd"],
        unserved_penalty=terms["unserved_penalty_per_mcf"],
        surplus_resale_fraction=terms["surplus_resale_fraction"],
    )


def rule_of_thumb_for(
    demand: np.ndarray, months: tuple[date, ...], assumptions: SupplyAssumptions
) -> Commitments:
    """The planner's usual plan, without paying standby for winter peaking that is unavailable."""
    rule = rule_of_thumb_commitments(
        demand.mean(axis=0), np.array([m.month for m in months]), assumptions
    )
    peaking_available = assumptions.monthly(assumptions.peaking_capacity, len(months)) > 0
    return replace(rule, peaking_active=rule.peaking_active & peaking_available)


def with_usual_maintenance(assumptions: SupplyAssumptions) -> SupplyAssumptions:
    """The same assumptions with every overhaul pinned to its usual date."""
    pinned = tuple(OverhaulJob(job.asset_id, job.usual, (job.usual,)) for job in assumptions.maintenance)
    return replace(assumptions, maintenance=pinned)


def fit_strategies(
    demand: np.ndarray,
    months: tuple[date, ...],
    prices: np.ndarray,
    assumptions: SupplyAssumptions,
    time_limit_seconds: float | None = None,
) -> dict[str, SolvedPlan]:
    """Each strategy's commitments made for these weather years, and what they cost on them."""
    optimised = solve_supply_plan(demand, prices, assumptions, time_limit_seconds=time_limit_seconds)
    rule_commitments = rule_of_thumb_for(demand, months, assumptions)
    plans = {
        OPTIMISED: optimised,
        RULE_OF_THUMB: solve_supply_plan(demand, prices, assumptions, fixed=rule_commitments),
    }
    if assumptions.maintenance:
        plans[OPTIMISED_FIXED_MAINTENANCE] = solve_supply_plan(
            demand, prices, with_usual_maintenance(assumptions), time_limit_seconds=time_limit_seconds
        )
    return plans


def held_out_outcomes(
    demand: np.ndarray,
    months: tuple[date, ...],
    prices: np.ndarray,
    assumptions: SupplyAssumptions,
    time_limit_seconds: float | None = None,
) -> dict[str, list[Outcome]]:
    """Each strategy's outcome in every weather year, in the order of `demand`, under commitments made without
    that year.

    The folds share `time_limit_seconds`. Returns nothing when there is only one year.
    """
    n_years = len(demand)
    folds = min(HOLDOUT_FOLDS, n_years)
    if folds < 2:
        return {}
    fold_time_limit = None if time_limit_seconds is None else time_limit_seconds / folds
    outcomes: dict[str, list[Outcome]] = {}
    for fold in range(folds):
        held_out = np.arange(n_years) % folds == fold
        fitted = fit_strategies(demand[~held_out], months, prices, assumptions, fold_time_limit)
        for name, plan in fitted.items():
            # The usual-date overhauls are part of the commitments, so the full assumptions score them too.
            scored = solve_supply_plan(demand[held_out], prices, assumptions, fixed=plan.commitments)
            by_year = outcomes.setdefault(name + OUT_OF_SAMPLE_SUFFIX, [None] * n_years)
            for year_index, outcome in zip(np.flatnonzero(held_out), scored.outcomes, strict=True):
                by_year[year_index] = outcome
    return outcomes


def score_on_reference(
    scenarios: ScenarioSet,
    adjustment: DemandAdjustment,
    prices: np.ndarray,
    assumptions: SupplyAssumptions,
    fitted: dict[str, SolvedPlan],
) -> dict[str, SolvedPlan]:
    """Each strategy's commitments costed on the reference weather years, without refitting them.

    A plan fitted to the reference window already is that, so it is returned unsolved.
    """
    if scenarios.reference is None:
        return fitted
    demand = adjusted_demand(scenarios.reference, adjustment)
    return {
        name: solve_supply_plan(demand, prices, assumptions, fixed=plan.commitments)
        for name, plan in fitted.items()
    }


def build_supply_plan(
    scenarios: ScenarioSet,
    demand: np.ndarray,
    prices: np.ndarray,
    assumptions: SupplyAssumptions,
    fitted: dict[str, SolvedPlan],
    held_out: dict[str, list[Outcome]],
    maintenance: pd.DataFrame,
    without_flood: dict[str, SolvedPlan] | None = None,
    on_reference: dict[str, SolvedPlan] | None = None,
) -> SupplyPlan:
    """Fill every SupplyPlan column from the strategies fitted to all scenarios.

    `held_out` adds one row per strategy to the comparison, in the order given.
    `without_flood` holds the in-sample strategies fitted as if no storm could happen; without it the
    flood-free commitments and premiums are left blank.
    `on_reference` holds the in-sample strategies costed on the reference weather years; without it the fit's own
    years are the reference.
    """
    n_months = len(scenarios.months)
    optimised = fitted[OPTIMISED]
    by_month = pd.DataFrame({
        "month": list(scenarios.months),
        "nomination_mmcf": optimised.commitments.nominations,
        "peaking_active": optimised.commitments.peaking_active,
        "mean_demand_mmcf": demand.mean(axis=0),
        "pipeline_cap_mmcf": assumptions.pipeline_available(optimised.commitments.overhauls, n_months),
        "peaking_cap_mmcf": assumptions.monthly(assumptions.peaking_capacity, n_months),
        "storage_cap_mmcf": assumptions.monthly(assumptions.storage_capacity, n_months),
        "citygate_price": prices,
        # What the plan expects to do once the weather is known: the mean over the fitted weather years of
        # each year's figure, which is already the probability-weighted mean over the storm surges.
        "expected_storage_withdrawn_mmcf": np.mean(
            [o.storage_withdrawn_by_month_mmcf for o in optimised.outcomes], axis=0
        ),
        "expected_storage_injected_mmcf": np.mean(
            [o.storage_injected_by_month_mmcf for o in optimised.outcomes], axis=0
        ),
        "expected_peaking_mmcf": np.mean([o.peaking_by_month_mmcf for o in optimised.outcomes], axis=0),
        "expected_unserved_mmcf": np.mean([o.unserved_by_month_mmcf for o in optimised.outcomes], axis=0),
    })
    flood_free = (without_flood or {}).get(OPTIMISED)
    by_month = by_month.join(flood_free_commitments(n_months, flood_free.commitments if flood_free else None))
    outcomes = pd.DataFrame([
        {
            "scenario": s,
            "weather_year": year,
            "total_cost_musd": o.total_cost_musd,
            "unserved_mmcf": o.unserved_mmcf,
            "served_fraction": o.served_fraction,
            "peaking_mmcf": o.peaking_mmcf,
            "storage_withdrawn_mmcf": o.storage_withdrawn_mmcf,
            "surplus_resold_mmcf": o.surplus_resold_mmcf,
        }
        for s, (year, o) in enumerate(zip(scenarios.weather_years, optimised.outcomes, strict=True))
    ])
    compared = {**{name: plan.outcomes for name, plan in fitted.items()}, **held_out}
    strategies = pd.DataFrame([
        {
            "strategy": name,
            "expected_cost_musd": float(np.mean([o.total_cost_musd for o in scored])),
            "served_fraction": float(np.mean([o.served_fraction for o in scored])),
        }
        for name, scored in compared.items()
    ])
    _add_risk_premium(strategies, without_flood or {})
    # Only the in-sample strategies keep an outcome per surge state, so the held-out rows are left blank.
    strategies["lowest_served_fraction"] = strategies["strategy"].map(
        {name: lowest_served_fraction(plan) for name, plan in fitted.items()}
    )
    _add_reference_scores(strategies, on_reference or fitted)
    return SupplyPlan(
        months=scenarios.months,
        by_month=by_month,
        outcomes=outcomes,
        strategies=strategies,
        strategy_outcomes=strategy_outcome_table(scenarios.weather_years, compared),
        expected_cost_musd=optimised.expected_cost_musd,
        served_fraction=float(outcomes["served_fraction"].mean()),
        maintenance=maintenance,
        surge_outcomes=surge_outcome_table(scenarios.weather_years, demand, assumptions, optimised),
    )


def _add_risk_premium(strategies: pd.DataFrame, without_flood: dict[str, SolvedPlan]) -> None:
    """What flood risk adds to each strategy's expected cost. Blank where no flood-free fit was made."""
    flood_free_cost = strategies["strategy"].map(
        {name: plan.expected_cost_musd for name, plan in without_flood.items()}
    ).astype(float)
    strategies["expected_cost_without_flood_risk_musd"] = flood_free_cost
    strategies["flood_risk_premium_musd"] = strategies["expected_cost_musd"] - flood_free_cost


def _add_reference_scores(strategies: pd.DataFrame, on_reference: dict[str, SolvedPlan]) -> None:
    """Expected cost and single worst case on the reference weather years. Blank on the held-out rows."""
    strategies["reference_expected_cost_musd"] = strategies["strategy"].map(
        {name: plan.expected_cost_musd for name, plan in on_reference.items()}
    )
    strategies["reference_lowest_served_fraction"] = strategies["strategy"].map(
        {name: lowest_served_fraction(plan) for name, plan in on_reference.items()}
    )


def flood_free_commitments(n_months: int, commitments: Commitments | None) -> pd.DataFrame:
    """The monthly commitments of the plan fitted with no storm possible, blank when there is no such fit."""
    return pd.DataFrame({
        "nomination_without_flood_mmcf": np.full(n_months, np.nan) if commitments is None
        else commitments.nominations,
        "peaking_active_without_flood": [None] * n_months if commitments is None
        else commitments.peaking_active,
    })


@dataclass(frozen=True)
class MovedCommitments:
    """The commitments of the optimised plan that differ from those it would make with no storm possible."""

    nomination_months: tuple
    peaking_months: tuple
    overhauls: tuple[str, ...]  # asset ids

    @property
    def count(self) -> int:
        return len(self.nomination_months) + len(self.peaking_months) + len(self.overhauls)


def commitments_moved_by_flood(by_month: pd.DataFrame, maintenance: pd.DataFrame) -> MovedCommitments:
    """Compare a plan's monthly and overhaul commitments with its ``..._without_flood`` columns."""
    nominations = (by_month["nomination_mmcf"] - by_month["nomination_without_flood_mmcf"]).abs()
    peaking = by_month["peaking_active"].astype(bool) != by_month["peaking_active_without_flood"].astype(bool)
    overhauls = (
        (pd.to_datetime(maintenance["chosen_month"]) != pd.to_datetime(maintenance["chosen_month_without_flood"]))
        | (maintenance["kept_usual_date"].astype(bool) != maintenance["kept_usual_date_without_flood"].astype(bool))
    )
    return MovedCommitments(
        nomination_months=tuple(by_month.loc[nominations > FLOOD_MOVE_TOLERANCE_MMCF, "month"]),
        peaking_months=tuple(by_month.loc[peaking, "month"]),
        overhauls=tuple(sorted(maintenance.loc[overhauls, "asset_id"])),
    )


def strategy_outcome_table(weather_years: tuple[int, ...], compared: dict[str, list[Outcome]]) -> pd.DataFrame:
    """One row per strategy and weather year, from outcomes listed in the order of the weather years."""
    return pd.DataFrame([
        {
            "strategy": name,
            "weather_year": year,
            "total_cost_musd": o.total_cost_musd,
            "unserved_mmcf": o.unserved_mmcf,
            "served_fraction": o.served_fraction,
        }
        for name, outcomes in compared.items()
        for year, o in zip(weather_years, outcomes, strict=True)
    ])


def lowest_served_fraction(plan: SolvedPlan) -> float:
    """The single worst case: the lowest served fraction in any weather year under any surge state.

    Only surge states with a chance are solved (SupplyAssumptions.states), so every case here can happen.
    """
    return min(o.served_fraction for _, outcomes in plan.surge_outcomes for o in outcomes)


def surge_outcome_table(
    weather_years: tuple[int, ...], demand: np.ndarray, assumptions: SupplyAssumptions, plan: SolvedPlan
) -> pd.DataFrame:
    """The optimised plan's cost and service for every surge state and weather year, beside the ceiling."""
    rows = []
    for state, outcomes in plan.surge_outcomes:
        for s, (year, o) in enumerate(zip(weather_years, outcomes, strict=True)):
            bound = capacity_bound(demand[s], state, assumptions)
            rows.append({
                "scenario": s,
                "weather_year": year,
                "surge_m": state.surge_m,
                "probability": state.probability,
                "total_cost_musd": o.total_cost_musd,
                "unserved_mmcf": o.unserved_mmcf,
                "served_fraction": o.served_fraction,
                "peaking_mmcf": o.peaking_mmcf,
                "capacity_bound_served_fraction": bound.served_fraction,
                "capacity_bound_unserved_mmcf": bound.unserved_mmcf,
                "capacity_bound_limits": ", ".join(bound.limits),
            })
    return pd.DataFrame(rows)


def fit_without_flood(
    demand: np.ndarray,
    months: tuple[date, ...],
    prices: np.ndarray,
    terms: SupplyTerms,
    capacity: Capacity,
    fitted: dict[str, SolvedPlan],
    time_limit_seconds: float | None = None,
) -> dict[str, SolvedPlan]:
    """The in-sample strategies as they would be planned if no storm could happen."""
    if capacity.without_flood is None or _no_state_loses_capacity(capacity):
        return fitted
    flood_free = assumptions_from_terms(terms, capacity.without_flood)
    return fit_strategies(demand, months, prices, flood_free, time_limit_seconds)


def _no_state_loses_capacity(capacity: Capacity) -> bool:
    return all(
        np.array_equal(state.capacity.available(resource), capacity.without_flood.available(resource))
        for state in capacity.surge_states if state.probability > 0
        for resource in RESOURCES
    )


def value_site_protection(
    demand: np.ndarray,
    prices: np.ndarray,
    terms: SupplyTerms,
    capacity: Capacity,
    expected_cost_musd: float,
    time_limit_seconds: float | None = None,
) -> pd.DataFrame:
    """What protecting each flooded site from flood is worth to the optimised plan in the plan year.

    ``value_musd`` is ``expected_cost_musd``, the optimised plan's cost, less its cost when re-solved with the
    site protected. It is the most a year of protection is worth to the plan, and holds only under the twin's
    surge state probabilities, which are assumed and not measured, unless the run set a storm as certain.
    Unserved gas costs the filed penalty and nothing else, and repair costs and safety are left out, so on those
    counts it understates what protection is worth, as the flood premium understates what flood risk costs. The
    plan also sees each weather year's demand in advance, which could bias either figure either way. The plan
    minimises expected cost and not the worst case, so protecting a site may not lift
    ``lowest_served_fraction``, for one when another resource binds.

    The ``EVERY_SITE`` row is the same program as the plan fitted with no storm possible, so its cost equals the
    optimised strategy's ``expected_cost_without_flood_risk_musd``, to the solver's gap. Every surge state is
    then left with the capacity of no storm, a what-if storm's included.
    """
    rows = []
    for protection in capacity.protections:
        protected = solve_supply_plan(
            demand, prices, assumptions_from_terms(terms, protection.capacity),
            time_limit_seconds=time_limit_seconds,
        )
        rows.append({
            "asset_id": protection.asset_id,
            "resource": protection.resource,
            "protected_cost_musd": protected.expected_cost_musd,
            "value_musd": expected_cost_musd - protected.expected_cost_musd,
            "lowest_served_fraction": lowest_served_fraction(protected),
        })
    return pd.DataFrame(rows, columns=list(SupplyPlan.PROTECTION_COLUMNS))


def sites_by_value(site_protection: pd.DataFrame) -> pd.DataFrame:
    """The single-site rows, the most valuable first."""
    sites = site_protection[site_protection["asset_id"] != EVERY_SITE]
    return sites.sort_values(["value_musd", "asset_id"], ascending=[False, True])


def value_service_target(
    demand: np.ndarray,
    months: tuple[date, ...],
    prices: np.ndarray,
    terms: SupplyTerms,
    capacity: Capacity,
    expected_cost_musd: float,
    time_limit_seconds: float | None = None,
) -> pd.DataFrame:
    """What meeting the service target in every case costs, and what protecting a site is then worth.

    One row for the plan with nothing protected (``NO_SITE``) and one for each protection, each the cheapest
    plan that serves ``SERVICE_TARGET`` of demand in every weather year under every surge state.
    ``added_cost_musd`` is that cost less ``expected_cost_musd``, the optimised plan's, which has no target and
    nothing protected. ``protection_value_musd`` is the ``NO_SITE`` cost less the row's: what the protection is
    worth to a plan that must meet the target. It is blank on the ``NO_SITE`` row, and wherever either plan
    does not exist (``status`` says why). The caveats of value_site_protection apply to every figure.
    """
    cases = [(NO_SITE, capacity)]
    cases += [(protection.asset_id, protection.capacity) for protection in capacity.protections]
    table = pd.DataFrame(
        [
            {"asset_id": asset_id, **_plan_meeting_target(
                demand, months, prices, assumptions_from_terms(terms, protected), time_limit_seconds
            )}
            for asset_id, protected in cases
        ],
        columns=list(SupplyPlan.SERVICE_TARGET_COLUMNS),
    )
    numbers = [
        "ceiling_served_fraction", "expected_cost_musd", "lowest_served_fraction", "nominated_mmcf", "relative_gap",
    ]
    table[numbers] = table[numbers].astype(float)
    table["added_cost_musd"] = table["expected_cost_musd"] - expected_cost_musd
    unprotected_cost = table.loc[table["asset_id"] == NO_SITE, "expected_cost_musd"].iloc[0]
    table["protection_value_musd"] = (unprotected_cost - table["expected_cost_musd"]).where(
        table["asset_id"] != NO_SITE
    )
    return table


def _plan_meeting_target(
    demand: np.ndarray,
    months: tuple[date, ...],
    prices: np.ndarray,
    assumptions: SupplyAssumptions,
    time_limit_seconds: float | None,
) -> dict:
    """The row for one capacity. The ceiling is checked first, so a hopeless target is not solved for.

    TARGET_MET and CEILING_SHORT follow the strict verdict used everywhere else, ``served >= SERVICE_TARGET``.
    The ceiling comes from its own solve, so one a hair below the target may be solver noise: it is only
    ruled out unsolved when it is short by more than that.
    """
    ceiling = lowest_ceiling_served_fraction(demand, assumptions)
    if ceiling < SERVICE_TARGET - AT_BOUND_TOLERANCE:
        return {"status": CEILING_SHORT, "ceiling_served_fraction": ceiling}
    try:
        plan = _find_plan_meeting_target(demand, prices, assumptions, time_limit_seconds)
    except SolveStoppedError:
        return {"status": UNDECIDED, "ceiling_served_fraction": ceiling}
    if plan is None:
        status = CEILING_SHORT if ceiling < SERVICE_TARGET else NO_PLAN_MEETS
        return {"status": status, "ceiling_served_fraction": ceiling}
    return {
        "status": TARGET_MET,
        "ceiling_served_fraction": ceiling,
        "expected_cost_musd": plan.expected_cost_musd,
        "lowest_served_fraction": lowest_served_fraction(plan),
        **_commitment_summary(months, plan.commitments),
        "relative_gap": plan.relative_gap,
    }


def _find_plan_meeting_target(
    demand: np.ndarray, prices: np.ndarray, assumptions: SupplyAssumptions, time_limit_seconds: float | None
) -> SolvedPlan | None:
    """A plan whose worst case passes the strict verdict, or None when no attempt finds one.

    The floor with its margin comes first. It rejects a case that can reach the target but not the margin
    above it, so two more attempts follow. The plan with no floor is the one the optimised and protected
    figures report, so if it meets the target the study agrees with them. A floor with no margin finds the
    plans that must pay to reach exactly the target.
    """
    attempts = (
        {"service_floor": SERVICE_TARGET},
        {},
        {"service_floor": SERVICE_TARGET, "service_floor_margin": 0.0},
    )
    for attempt in attempts:
        try:
            plan = solve_supply_plan(
                demand, prices, assumptions, time_limit_seconds=time_limit_seconds, **attempt
            )
        except ServiceFloorError:
            continue
        if lowest_served_fraction(plan) >= SERVICE_TARGET:
            return plan
    return None


def value_weather_information(
    demand: np.ndarray,
    months: tuple[date, ...],
    prices: np.ndarray,
    assumptions: SupplyAssumptions,
    optimised: SolvedPlan,
    time_limit_seconds: float | None = None,
) -> pd.DataFrame:
    """What planning against every weather year is worth, and what knowing the year in advance would be worth.

    One row per plan, all costed on the weather years of ``demand``, each as likely as the others, with the surge
    states and their probabilities unchanged:

    * ``OPTIMISED``: the plan fitted to all the years.
    * ``MEAN_WEATHER``: the plan fitted to one demand path, the years' mean in each month, then costed on every
      year with its commitments fixed. Its cost less the optimised plan's is the value of the stochastic solution.
    * ``PERFECT_WEATHER``: the mean over the years of the cheapest plan for that year alone, the surge still
      unknown. The optimised plan's cost less this is the expected value of perfect information on the weather.
      Only within the model does it bound what knowing the weather better could save: it takes these years and
      their demand as the possible ones, and the recourse already sees the whole weather year, so it leaves out what
      a forecast is worth to the adjustments after the commitments.

    The optimised plan was chosen on these years, which favours it against the mean-weather plan.
    ``lowest_served_fraction`` and the commitments are blank for ``PERFECT_WEATHER``, which commits differently
    in every year.

    ``relative_gap`` is the solver's gap of the fit that chose the row's commitments, zero when it proved them
    optimal to within ``DEFAULT_RELATIVE_GAP``. On ``OPTIMISED`` it is the share of its cost that may sit above
    the true optimum: the value of the stochastic solution may be understated, and the value of perfect information
    overstated, by up to that share of the optimised plan's cost. On ``MEAN_WEATHER`` it is the gap of the fit to
    the mean demand, which does not bound how far the cost on every year would move with a better fit. It is blank
    for ``PERFECT_WEATHER``, whose one-year solves run with no time limit.
    """
    mean_fit, mean_on_every_year = plan_for_mean_weather(demand, prices, assumptions, time_limit_seconds)
    # One year is a tiny program, so these solves need no time limit.
    foresight_costs = [perfect_hindsight_outcome(year, prices, assumptions).total_cost_musd for year in demand]
    rows = [
        _weather_information_row(OPTIMISED, months, optimised, optimised.relative_gap),
        # Costing fixed commitments is exact, so the gap that matters is the one of the fit that chose them.
        _weather_information_row(MEAN_WEATHER, months, mean_on_every_year, mean_fit.relative_gap),
        {"plan": PERFECT_WEATHER, "expected_cost_musd": float(np.mean(foresight_costs))},
    ]
    return pd.DataFrame(rows, columns=list(SupplyPlan.WEATHER_INFORMATION_COLUMNS))


def plan_for_mean_weather(
    demand: np.ndarray,
    prices: np.ndarray,
    assumptions: SupplyAssumptions,
    time_limit_seconds: float | None = None,
) -> tuple[SolvedPlan, SolvedPlan]:
    """The fit to the years' mean demand in each month, and its commitments costed on every year."""
    mean_fit = solve_supply_plan(
        demand.mean(axis=0, keepdims=True), prices, assumptions, time_limit_seconds=time_limit_seconds
    )
    return mean_fit, solve_supply_plan(demand, prices, assumptions, fixed=mean_fit.commitments)


def _weather_information_row(name: str, months: tuple[date, ...], plan: SolvedPlan, relative_gap: float) -> dict:
    return {
        "plan": name,
        "expected_cost_musd": plan.expected_cost_musd,
        "relative_gap": relative_gap,
        "lowest_served_fraction": lowest_served_fraction(plan),
        **_commitment_summary(months, plan.commitments),
    }


def _commitment_summary(months: tuple[date, ...], commitments: Commitments) -> dict:
    return {
        "nominated_mmcf": float(commitments.nominations.sum()),
        "peaking_months": ", ".join(
            f"{month:%Y-%m}" for month, active in zip(months, commitments.peaking_active, strict=True) if active
        ),
        "overhaul_months": ", ".join(
            f"{overhaul.asset_id} {months[overhaul.start_month]:%Y-%m}" for overhaul in commitments.overhauls
        ),
    }


def plan_supply(
    scenarios: ScenarioSet,
    adjustment: DemandAdjustment,
    terms: SupplyTerms,
    capacity: Capacity,
    gas_monthly: pd.DataFrame,
    time_limit_seconds: float | None = None,
) -> SupplyPlan:
    """The expected-cost supply plan and overhaul schedule, compared with the other strategies in and out of sample."""
    demand = adjusted_demand(scenarios, adjustment)
    prices = citygate_prices_for_plan(gas_monthly, scenarios.months)
    assumptions = assumptions_from_terms(terms, capacity)

    fitted = fit_strategies(demand, scenarios.months, prices, assumptions, time_limit_seconds)
    held_out = held_out_outcomes(demand, scenarios.months, prices, assumptions, time_limit_seconds)
    without_flood = fit_without_flood(
        demand, scenarios.months, prices, terms, capacity, fitted, time_limit_seconds
    )
    on_reference = score_on_reference(scenarios, adjustment, prices, assumptions, fitted)
    schedule = maintenance_schedule(
        capacity,
        assumptions.maintenance,
        fitted[OPTIMISED].commitments.overhauls,
        without_flood[OPTIMISED].commitments.overhauls,
    )
    plan = build_supply_plan(
        scenarios, demand, prices, assumptions, fitted, held_out, schedule, without_flood, on_reference
    )
    site_protection = value_site_protection(
        demand, prices, terms, capacity, plan.expected_cost_musd, time_limit_seconds
    )
    weather_information = value_weather_information(
        demand, scenarios.months, prices, assumptions, fitted[OPTIMISED], time_limit_seconds
    )
    service_target = value_service_target(
        demand, scenarios.months, prices, terms, capacity, plan.expected_cost_musd, time_limit_seconds
    )
    return replace(
        plan,
        site_protection=site_protection,
        weather_information=weather_information,
        service_target=service_target,
    )
