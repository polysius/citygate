"""The supply plan at its boundary: artifacts in, SupplyPlan out, and how it reacts to each upstream input.

Scenarios are shaped like Massachusetts send-out: about 5,000 to 40,000 MMcf a month, peaking in winter.
The perturbation tests are the proof that the plan really depends on the forecaster, the recommender,
the filed contract terms and the asset-derived capacity.
"""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.core.contracts import (
    EVERY_SITE,
    NO_SITE,
    Capacity,
    DemandAdjustment,
    ScenarioSet,
    SiteProtection,
    SupplyPlan,
    SupplyTerms,
    SurgeCapacity,
    plan_months,
)
from citygate.core.memo import cache_by_content
from citygate.decision.nodes import register
from citygate.decision.optimisation import Commitments, ServiceFloorError, SupplyAssumptions, solve_supply_plan
from citygate.decision.planning import (
    CEILING_SHORT,
    MEAN_WEATHER,
    OPTIMISED,
    OPTIMISED_OUT_OF_SAMPLE,
    PERFECT_WEATHER,
    RULE_OF_THUMB,
    RULE_OF_THUMB_OUT_OF_SAMPLE,
    SERVICE_TARGET,
    TARGET_MET,
    adjusted_demand,
    assumptions_from_terms,
    citygate_prices_for_plan,
    plan_supply,
    sites_by_value,
    value_service_target,
)
from citygate.graph.model import NodeRegistry
from citygate.graph.testing import run_node
from citygate.world.fleet import FILED_SUPPLY_TERMS
from tests.timing import stopwatch

MONTHS = plan_months(date(2026, 9, 1))  # September to August
JANUARY = 4
# Normal total send-out (MMcf) for September to August, and how much of each month's weather swing is felt.
NORMAL_TOTAL_MMCF = np.array(
    [6_000, 10_000, 22_000, 33_000, 40_000, 34_000, 25_000, 15_000, 9_000, 6_000, 5_000, 5_500.0]
)
WEATHER_SENSITIVITY = np.array([0.1, 0.3, 0.7, 1.0, 1.0, 1.0, 0.7, 0.4, 0.2, 0.1, 0.0, 0.0])
N_SCENARIOS = 36


def scenario_set(n: int = N_SCENARIOS, seed: int = 7) -> ScenarioSet:
    """One scenario per weather year: a seeded cold or mild swing applied to the winter months."""
    swing = np.random.default_rng(seed).normal(0.0, 0.15, size=(n, 1))
    total = NORMAL_TOTAL_MMCF * (1 + swing * WEATHER_SENSITIVITY)
    return ScenarioSet(
        months=MONTHS,
        weather_years=tuple(range(1990, 1990 + n)),
        residential_mmcf=0.6 * total,
        commercial_mmcf=0.4 * total,
    )


def adjustment(reduction_mmcf: np.ndarray | None = None) -> DemandAdjustment:
    reduction = np.zeros(12) if reduction_mmcf is None else reduction_mmcf
    detail = pd.DataFrame(columns=list(DemandAdjustment.DETAIL_COLUMNS))
    return DemandAdjustment(months=MONTHS, residential_reduction_mmcf=reduction, detail=detail)


def terms(**changes: float) -> SupplyTerms:
    return SupplyTerms(values={**FILED_SUPPLY_TERMS, **changes}, citations={})


def capacity(**by_resource: np.ndarray) -> Capacity:
    full = {resource: np.ones(12) for resource in ("pipeline", "peaking", "storage")}
    detail = pd.DataFrame(columns=list(Capacity.DETAIL_COLUMNS))
    return Capacity(months=MONTHS, detail=detail, **{**full, **by_resource})


@pytest.fixture
def gas_monthly(real_gold) -> pd.DataFrame:
    return real_gold.query("SELECT month, citygate_price FROM fct_gas_monthly ORDER BY month")


def plan_with(gas_monthly, *, scenarios=None, adj=None, filed=None, cap=None) -> SupplyPlan:
    return plan_supply(
        scenarios or scenario_set(),
        adj or adjustment(),
        filed or terms(),
        cap or capacity(),
        gas_monthly,
        time_limit_seconds=25.0,
    )


# --- The plan on realistic inputs ----------------------------------------------------------------


# Many tests read the plan made from the default inputs, and solving it takes seconds. The cache solves it once
# and hands every test its own copy. The time-budget test calls ``plan_with`` itself, so it times a real solve.
_cached_plan_with = cache_by_content(plan_with)


@pytest.fixture
def baseline(gas_monthly) -> SupplyPlan:
    return _cached_plan_with(gas_monthly)


def test_every_supply_plan_column_is_filled_for_every_month_and_scenario(baseline):
    plan = baseline
    assert tuple(plan.by_month["month"]) == MONTHS
    assert list(plan.outcomes["weather_year"]) == list(scenario_set().weather_years)
    assert not plan.by_month.isna().any().any()
    assert not plan.outcomes.isna().any().any()
    assert set(plan.strategies["strategy"]) == {
        OPTIMISED, RULE_OF_THUMB, OPTIMISED_OUT_OF_SAMPLE, RULE_OF_THUMB_OUT_OF_SAMPLE,
    }


def test_expected_monthly_flows_add_up_to_the_yearly_means_and_match_the_solved_values(gas_monthly):
    # Half the pipeline, so that the plan draws on storage and peaking and leaves some demand unserved.
    tight = capacity(pipeline=np.full(12, 0.5))
    plan = plan_with(gas_monthly, cap=tight)

    for column in ("storage_withdrawn_mmcf", "peaking_mmcf", "unserved_mmcf"):
        assert plan.outcomes[column].mean() > 0  # the test can fail
        assert plan.by_month[f"expected_{column}"].sum() == pytest.approx(plan.outcomes[column].mean())

    # Injection is stored by month only.
    solved = solve_supply_plan(
        adjusted_demand(scenario_set(), adjustment()),
        citygate_prices_for_plan(gas_monthly, MONTHS),
        assumptions_from_terms(terms(), tight),
    )
    injected = np.mean([o.storage_injected_by_month_mmcf for o in solved.outcomes], axis=0)
    assert injected.sum() > 0
    assert plan.by_month["expected_storage_injected_mmcf"].to_numpy() == pytest.approx(injected, abs=1e-6)


def test_nominations_respect_the_filed_pipeline_limits(baseline):
    nominations = baseline.nominations_mmcf
    cap = FILED_SUPPLY_TERMS["pipeline_capacity_mmcf"]
    assert (nominations <= cap + 1e-6).all()
    assert (nominations >= cap * FILED_SUPPLY_TERMS["pipeline_min_take_fraction"] - 1e-6).all()


def test_optimised_plan_is_no_costlier_than_the_rule_of_thumb_on_the_same_scenarios(baseline):
    by_strategy = baseline.strategies.set_index("strategy")["expected_cost_musd"]

    assert by_strategy[OPTIMISED] <= by_strategy[RULE_OF_THUMB] + 1e-9
    assert by_strategy[OPTIMISED] == pytest.approx(baseline.expected_cost_musd)
    assert baseline.expected_cost_musd == pytest.approx(baseline.outcomes["total_cost_musd"].mean())


def test_the_supply_plan_with_36_scenarios_solves_within_the_time_budget(gas_monthly):
    with stopwatch() as timing:
        plan_with(gas_monthly)
    # The plan took 2.6 to 3.0 s of CPU when this budget was set; about 3 times that.
    assert timing.cpu_seconds < 9.0


# --- Weather years the plan has not seen -----------------------------------------------------------


def with_one_extreme_year(n_mild: int = 11) -> ScenarioSet:
    """Identical mild years and one whose January is far colder than any of them."""
    total = np.tile(NORMAL_TOTAL_MMCF * 0.8, (n_mild + 1, 1))
    total[5, JANUARY] = 1.5 * NORMAL_TOTAL_MMCF[JANUARY]
    return ScenarioSet(
        months=MONTHS,
        weather_years=tuple(range(1990, 1990 + n_mild + 1)),
        residential_mmcf=0.6 * total,
        commercial_mmcf=0.4 * total,
    )


def test_a_plan_scored_on_years_it_did_not_see_is_never_cheaper_than_the_fit_to_all_years(baseline):
    cost = baseline.strategies.set_index("strategy")["expected_cost_musd"]

    assert cost[OPTIMISED_OUT_OF_SAMPLE] >= cost[OPTIMISED] - 1e-2


def test_the_held_out_plan_was_not_fitted_to_the_year_it_is_scored_on(gas_monthly):
    plan = plan_with(gas_monthly, scenarios=with_one_extreme_year())

    served = plan.strategies.set_index("strategy")["served_fraction"]
    # Only a plan that saw the extreme January prepares for it.
    assert served[OPTIMISED_OUT_OF_SAMPLE] < served[OPTIMISED]


def test_a_single_weather_year_leaves_nothing_to_hold_out(gas_monthly):
    plan = plan_with(gas_monthly, scenarios=scenario_set(n=1))

    assert list(plan.strategies["strategy"]) == [OPTIMISED, RULE_OF_THUMB]


# --- The reference weather years --------------------------------------------------------------------


def _reference_scores(plan: SupplyPlan) -> pd.Series:
    columns = ["reference_expected_cost_musd", "reference_lowest_served_fraction"]
    return plan.strategies.set_index("strategy").loc[OPTIMISED, columns]


def test_a_plan_fitted_to_the_reference_years_scores_the_same_on_them(baseline):
    scores = _reference_scores(baseline)

    assert scores["reference_expected_cost_musd"] == baseline.expected_cost_musd
    assert scores["reference_lowest_served_fraction"] == pytest.approx(
        baseline.surge_outcomes["served_fraction"].min()
    )


def test_a_plan_fitted_to_mild_years_is_costed_on_the_reference_years_too(gas_monthly):
    every_year = with_one_extreme_year()
    mild = ScenarioSet(
        months=MONTHS,
        weather_years=every_year.weather_years[:5],
        residential_mmcf=every_year.residential_mmcf[:5],
        commercial_mmcf=every_year.commercial_mmcf[:5],
        reference=every_year,
    )

    plan = plan_with(gas_monthly, scenarios=mild)
    scores = _reference_scores(plan)

    # The extreme January is in the reference years only, so the plan is dearer and serves less there.
    assert scores["reference_expected_cost_musd"] > plan.expected_cost_musd
    assert scores["reference_lowest_served_fraction"] < plan.surge_outcomes["served_fraction"].min()
    held_out = plan.strategies.set_index("strategy").loc[OPTIMISED_OUT_OF_SAMPLE]
    assert pd.isna(held_out["reference_expected_cost_musd"])


# --- Prices -----------------------------------------------------------------------------------------


def test_plan_prices_are_the_calendar_month_mean_of_the_last_three_complete_years():
    months = pd.date_range("2018-01-01", "2026-08-01", freq="MS")
    price = (months.year - 2000) * 10.0 + months.month  # 2023 -> 230 + month, and so on
    history = pd.DataFrame({"month": months, "citygate_price": price})
    history.loc[history["month"] == "2026-03-01", "citygate_price"] = np.nan  # 2026 is incomplete anyway

    prices = citygate_prices_for_plan(history, MONTHS)

    # Complete years are ..., 2023, 2024, 2025 (2026 has no price for all twelve months).
    assert prices[0] == pytest.approx(np.mean([239, 249, 259]))  # September
    assert prices[4] == pytest.approx(np.mean([231, 241, 251]))  # January


def test_plan_prices_use_real_history_and_are_finite(gas_monthly):
    prices = citygate_prices_for_plan(gas_monthly, MONTHS)

    assert np.isfinite(prices).all()
    assert (prices > 0).all()


# --- Integration perturbations --------------------------------------------------------------------------


def test_a_positive_demand_adjustment_lowers_expected_cost_and_raises_no_nomination(gas_monthly, baseline):
    winter_savings = np.array([0, 0, 200, 600, 900, 700, 300, 0, 0, 0, 0, 0.0])

    adjusted = plan_with(gas_monthly, adj=adjustment(winter_savings))

    assert adjusted.expected_cost_musd < baseline.expected_cost_musd
    assert (adjusted.nominations_mmcf <= baseline.nominations_mmcf + 1e-3).all()


def test_demand_is_floored_at_zero_when_the_adjustment_exceeds_it(gas_monthly):
    everything = np.full(12, 1e6)

    plan = plan_with(gas_monthly, adj=adjustment(everything))

    assert (plan.by_month["mean_demand_mmcf"] == 0).all()
    assert plan.served_fraction == 1.0


def test_half_pipeline_availability_in_january_caps_the_nomination_and_raises_cost(gas_monthly, baseline):
    half = np.ones(12)
    half[JANUARY] = 0.5

    derated = plan_with(gas_monthly, cap=capacity(pipeline=half))

    filed_capacity = FILED_SUPPLY_TERMS["pipeline_capacity_mmcf"]
    assert derated.nominations_mmcf[JANUARY] <= 0.5 * filed_capacity + 1e-6
    assert derated.by_month["pipeline_cap_mmcf"][JANUARY] == pytest.approx(0.5 * filed_capacity)
    assert derated.expected_cost_musd > baseline.expected_cost_musd


def test_no_peaking_availability_in_a_month_means_no_peaking_volume_in_any_scenario(gas_monthly):
    january_down = np.ones(12)
    january_down[JANUARY] = 0.0
    demand = adjusted_demand(scenario_set(), adjustment())
    prices = citygate_prices_for_plan(gas_monthly, MONTHS)

    available = solve_supply_plan(demand, prices, assumptions_from_terms(terms(), capacity()))
    down = assumptions_from_terms(terms(), capacity(peaking=january_down))
    unavailable = solve_supply_plan(demand, prices, down)
    # Even a contract that is switched on gives no January gas when January has no peaking capacity.
    switched_on = Commitments(unavailable.commitments.nominations, np.ones(12, dtype=bool))
    forced_on = solve_supply_plan(demand, prices, down, fixed=switched_on)

    assert max(o.peaking_by_month_mmcf[JANUARY] for o in available.outcomes) > 0  # the test can fail
    for solved in (unavailable, forced_on):
        assert all(o.peaking_by_month_mmcf[JANUARY] == pytest.approx(0, abs=1e-9) for o in solved.outcomes)
    assert not unavailable.commitments.peaking_active[JANUARY]  # no standby fee for gas it cannot get


def test_doubling_the_filed_peaking_capacity_changes_the_plan_and_does_not_raise_cost(gas_monthly, baseline):
    doubled = terms(peaking_capacity_mmcf=2 * FILED_SUPPLY_TERMS["peaking_capacity_mmcf"])

    plan = plan_with(gas_monthly, filed=doubled)

    assert plan.expected_cost_musd <= baseline.expected_cost_musd + 1e-9
    assert not np.allclose(plan.by_month["peaking_cap_mmcf"], baseline.by_month["peaking_cap_mmcf"])
    assert plan.outcomes["peaking_mmcf"].sum() != pytest.approx(baseline.outcomes["peaking_mmcf"].sum())


# --- The graph nodes ---------------------------------------------------------------------------------------


def test_the_plan_node_sets_a_supply_plan_from_its_input_pins(run_context):
    registry = NodeRegistry()
    register(registry)

    outputs = run_node(
        registry.find("decision.plan"),
        run_context,
        inputs={
            "scenarios": scenario_set(n=6),
            "adjustment": adjustment(),
            "terms": terms(),
            "capacity": capacity(),
            "lakehouse": None,
        },
    )

    assert isinstance(outputs["plan"], SupplyPlan)
    assert len(outputs["plan"].outcomes) == 6


def test_the_variance_node_sets_a_report_whose_effects_add_up(run_context):
    registry = NodeRegistry()
    register(registry)

    report = run_node(registry.find("decision.variance"), run_context, inputs={"lakehouse": None})["variance"]

    frame = report.frame
    assert len(frame) == 12
    effects = frame[["weather_effect_musd", "volume_effect_musd", "mix_effect_musd", "price_effect_musd"]]
    np.testing.assert_allclose(effects.sum(axis=1), frame["total_variance_musd"], rtol=0, atol=1e-9)


# --- What protecting a site from flood is worth ---------------------------------------------------


def flooded_peaking_capacity() -> Capacity:
    """One surge in ten takes most of January and February peaking, all of it at one site."""
    dry = capacity()
    share_left = np.ones(12)
    share_left[[JANUARY, JANUARY + 1]] = 0.2
    states = (SurgeCapacity(0.0, 0.9, dry), SurgeCapacity(3.0, 0.1, capacity(peaking=share_left)))
    at_risk = replace(dry, surge_states=states, risk_month=MONTHS[JANUARY], without_flood=dry)
    protected = replace(at_risk, surge_states=(states[0], SurgeCapacity(3.0, 0.1, dry)))
    protections = (SiteProtection("LNG-A", "peaking", protected), SiteProtection(EVERY_SITE, None, protected))
    return replace(at_risk, protections=protections)


def _plan_with_flooded_peaking(gas_monthly) -> SupplyPlan:
    return plan_with(gas_monthly, cap=flooded_peaking_capacity())


# Keyed on the prices alone: every flooded capacity is made with new artifact ids, so it never matches another.
_cached_plan_with_flooded_peaking = cache_by_content(_plan_with_flooded_peaking)


@pytest.fixture
def flooded_plan(gas_monthly) -> SupplyPlan:
    return _cached_plan_with_flooded_peaking(gas_monthly)


def test_protecting_the_flooded_site_saves_the_whole_flood_premium_and_lifts_the_worst_case(flooded_plan):
    protection = flooded_plan.site_protection.set_index("asset_id")
    optimised = flooded_plan.strategies.set_index("strategy").loc[OPTIMISED]

    for row in (protection.loc["LNG-A"], protection.loc[EVERY_SITE]):
        assert row["protected_cost_musd"] == pytest.approx(
            optimised["expected_cost_without_flood_risk_musd"], abs=0.01
        )
        assert row["value_musd"] == pytest.approx(optimised["flood_risk_premium_musd"], abs=0.01)
        assert row["value_musd"] > 0
        assert row["lowest_served_fraction"] >= optimised["lowest_served_fraction"]
    assert list(sites_by_value(flooded_plan.site_protection)["asset_id"]) == ["LNG-A"]
    assert "art_site_protection" in flooded_plan.tables()


def test_a_run_that_weighs_no_surge_states_no_protection(baseline):
    assert baseline.site_protection.empty
    assert "art_site_protection" not in baseline.tables()


# --- Meeting the service target in every case -------------------------------------------------------


def floored_problem() -> tuple[np.ndarray, np.ndarray, SupplyAssumptions]:
    """A rare cold January that is cheaper to leave short than to stand by peaking for."""
    mild, cold = np.full(12, 100.0), np.full(12, 100.0)
    cold[JANUARY] = 200.0
    demand = np.array([mild] * 9 + [cold])
    assumptions = SupplyAssumptions(
        pipeline_capacity=120.0, storage_capacity=0.0, peaking_capacity=80.0,
        peaking_standby_fee_musd=50.0, unserved_penalty=20.0,
    )
    return demand, np.full(12, 5.0), assumptions


def lowest_served(plan) -> float:
    return min(outcome.served_fraction for outcome in plan.outcomes)


def test_a_service_floor_that_binds_costs_more_and_is_met_in_every_case():
    demand, prices, assumptions = floored_problem()

    free = solve_supply_plan(demand, prices, assumptions)
    floored = solve_supply_plan(demand, prices, assumptions, service_floor=0.98)

    assert lowest_served(free) < 0.98
    assert lowest_served(floored) >= 0.98
    assert floored.expected_cost_musd > free.expected_cost_musd


def test_a_service_floor_no_plan_can_meet_is_refused():
    demand, prices, assumptions = floored_problem()

    with pytest.raises(ServiceFloorError, match="No plan serves"):
        solve_supply_plan(demand, prices, replace(assumptions, peaking_capacity=0.0), service_floor=0.98)


def test_the_target_study_records_the_ceiling_where_only_protection_meets_the_target(flooded_plan):
    study = flooded_plan.service_target.set_index("asset_id")

    assert list(study.index) == [NO_SITE, "LNG-A", EVERY_SITE]
    assert study.loc[NO_SITE, "status"] == CEILING_SHORT
    assert study.loc[NO_SITE, "ceiling_served_fraction"] < SERVICE_TARGET
    assert pd.isna(study.loc[NO_SITE, "expected_cost_musd"])
    assert study["protection_value_musd"].isna().all()
    assert study.loc["LNG-A", "status"] == TARGET_MET
    assert study.loc["LNG-A", "lowest_served_fraction"] >= SERVICE_TARGET
    assert "art_service_target" in flooded_plan.tables()


def test_the_target_study_prices_the_target_and_what_protection_is_then_worth():
    demand, prices, _ = floored_problem()
    dry = Capacity(
        months=MONTHS, pipeline=np.ones(12), peaking=np.ones(12), storage=np.ones(12),
        detail=pd.DataFrame(columns=list(Capacity.DETAIL_COLUMNS)),
    )
    flooded = replace(dry, peaking=np.full(12, 0.9))
    states = (SurgeCapacity(0.0, 0.9, dry), SurgeCapacity(3.0, 0.1, flooded))
    protected = replace(
        dry, surge_states=(states[0], SurgeCapacity(3.0, 0.1, dry)), risk_month=MONTHS[JANUARY], without_flood=dry
    )
    at_risk = replace(
        dry, surge_states=states, risk_month=MONTHS[JANUARY],
        without_flood=dry, protections=(SiteProtection("LNG-A", "peaking", protected),),
    )
    filed = terms(
        pipeline_capacity_mmcf=120.0, storage_capacity_mmcf=0.0, peaking_capacity_mmcf=80.0,
        peaking_standby_fee_musd=50.0, unserved_penalty_per_mcf=20.0,
    )
    unconstrained = solve_supply_plan(demand, prices, assumptions_from_terms(filed, at_risk))

    study = value_service_target(
        demand, MONTHS, prices, filed, at_risk, unconstrained.expected_cost_musd
    ).set_index("asset_id")

    assert (study["status"] == TARGET_MET).all()
    assert study.loc[NO_SITE, "added_cost_musd"] > 0
    assert study.loc["LNG-A", "protection_value_musd"] == pytest.approx(
        study.loc[NO_SITE, "expected_cost_musd"] - study.loc["LNG-A", "expected_cost_musd"]
    )


# --- Planning for an average winter, and knowing the winter in advance ------------------------------


def with_rare_cold_januaries() -> ScenarioSet:
    """Mostly mild years and a few far colder ones, so the mean January hides the one that matters."""
    total = np.tile(NORMAL_TOTAL_MMCF * 0.8, (8, 1))
    total[:2, JANUARY] = 1.5 * NORMAL_TOTAL_MMCF[JANUARY]
    return ScenarioSet(
        months=MONTHS,
        weather_years=tuple(range(1990, 1998)),
        residential_mmcf=0.6 * total,
        commercial_mmcf=0.4 * total,
    )


def weather_plans(plan: SupplyPlan) -> pd.DataFrame:
    return plan.weather_information.set_index("plan")


def test_a_plan_for_the_mean_weather_serves_the_cold_years_worse_and_costs_more(gas_monthly):
    plans = weather_plans(plan_with(gas_monthly, scenarios=with_rare_cold_januaries()))

    optimised, mean_weather = plans.loc[OPTIMISED], plans.loc[MEAN_WEATHER]
    assert mean_weather["expected_cost_musd"] > optimised["expected_cost_musd"] + 1.0
    assert mean_weather["lowest_served_fraction"] < optimised["lowest_served_fraction"] - 0.01


def test_knowing_the_weather_year_in_advance_never_costs_more(baseline):
    cost = weather_plans(baseline)["expected_cost_musd"]

    assert cost[PERFECT_WEATHER] <= cost[OPTIMISED] + 1e-2
    assert cost[OPTIMISED] <= cost[MEAN_WEATHER] + 1e-2
    assert cost[OPTIMISED] == pytest.approx(baseline.expected_cost_musd)


def test_one_weather_year_leaves_no_uncertainty_to_value(gas_monthly):
    cost = weather_plans(plan_with(gas_monthly, scenarios=scenario_set(n=1)))["expected_cost_musd"]

    assert cost[MEAN_WEATHER] == pytest.approx(cost[OPTIMISED], abs=1e-2)
    assert cost[PERFECT_WEATHER] == pytest.approx(cost[OPTIMISED], abs=1e-2)


def test_the_weather_information_table_is_stored_with_one_row_per_plan(baseline):
    stored = baseline.tables()["art_weather_information"]

    assert list(stored.columns) == list(SupplyPlan.WEATHER_INFORMATION_COLUMNS)
    assert list(stored["plan"]) == [OPTIMISED, MEAN_WEATHER, PERFECT_WEATHER]
    foresight = stored.set_index("plan").loc[PERFECT_WEATHER]
    assert foresight.drop("expected_cost_musd").isna().all()
