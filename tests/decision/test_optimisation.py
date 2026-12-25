import numpy as np
import pytest

from citygate.decision.optimisation import (
    Commitments,
    SupplyAssumptions,
    assumptions_from_scenarios,
    evaluate_commitments,
    perfect_hindsight_outcome,
    rule_of_thumb_commitments,
    solve_supply_plan,
)

N_MONTHS = 4
PRICES = np.full(N_MONTHS, 10.0)


def make_assumptions(**overrides) -> SupplyAssumptions:
    """Small, easy to reason about: 100 MMcf pipeline, no storage, no peaking."""
    settings = {
        "pipeline_capacity": 100.0,
        "storage_capacity": 0.0,
        "peaking_capacity": 0.0,
        "pipeline_min_take_fraction": 0.0,
    }
    settings.update(overrides)
    return SupplyAssumptions(**settings)


def test_demand_within_pipeline_capacity_costs_the_gas_bought():
    demand = np.array([40.0, 50.0, 60.0, 70.0])

    plan = solve_supply_plan(demand, PRICES, make_assumptions())

    assert plan.expected_cost_musd == pytest.approx(demand.sum() * 10 / 1000)
    assert plan.outcomes[0].served_fraction == pytest.approx(1)
    assert not plan.commitments.peaking_active.any()


def test_missing_prices_are_rejected_instead_of_solved():
    demand = np.array([40.0, 50.0, 60.0, 70.0])
    prices = np.array([10.0, np.nan, 10.0, 10.0])

    with pytest.raises(ValueError, match="finite"):
        solve_supply_plan(demand, prices, make_assumptions())


def test_demand_above_pipeline_capacity_without_other_supply_goes_unserved():
    demand = np.array([100.0, 150.0, 100.0, 100.0])

    outcome = solve_supply_plan(demand, PRICES, make_assumptions()).outcomes[0]

    assert outcome.unserved_mmcf == pytest.approx(50)
    assert outcome.shortfall_months == 1


def test_peaking_is_contracted_only_when_it_is_cheaper_than_the_shortfall():
    demand = np.array([100.0, 130.0, 100.0, 100.0])
    assumptions = make_assumptions(peaking_capacity=30.0, peaking_standby_fee_musd=0.1)

    plan = solve_supply_plan(demand, PRICES, assumptions)

    assert plan.commitments.peaking_active.tolist() == [False, True, False, False]
    assert plan.outcomes[0].peaking_mmcf == pytest.approx(30)


def test_peaking_standby_fee_is_not_paid_when_peaking_is_not_needed():
    demand = np.array([50.0, 50.0, 50.0, 50.0])
    assumptions = make_assumptions(peaking_capacity=30.0)

    plan = solve_supply_plan(demand, PRICES, assumptions)

    assert not plan.commitments.peaking_active.any()


def test_storage_moves_cheap_summer_gas_to_a_winter_peak():
    prices = np.array([5.0, 5.0, 20.0, 20.0])
    demand = np.array([50.0, 50.0, 150.0, 150.0])
    assumptions = make_assumptions(
        storage_capacity=100.0,
        storage_start_fraction=0.0,
        storage_injection_limit_fraction=1.0,
        storage_withdrawal_limit_fraction=1.0,
        storage_injection_fee=0.0,
        storage_withdrawal_fee=0.0,
    )

    outcome = solve_supply_plan(demand, prices, assumptions).outcomes[0]

    assert outcome.storage_withdrawn_mmcf > 0
    assert outcome.served_fraction == pytest.approx(1)


def test_fixed_commitments_are_respected():
    demand = np.array([60.0, 60.0, 60.0, 60.0])
    commitments = Commitments(
        nominations=np.array([80.0, 80.0, 80.0, 80.0]), peaking_active=np.zeros(4, dtype=bool)
    )

    plan = solve_supply_plan(demand, PRICES, make_assumptions(), fixed=commitments)

    np.testing.assert_allclose(plan.commitments.nominations, commitments.nominations)
    assert plan.outcomes[0].surplus_resold_mmcf == pytest.approx(80)


def test_over_buying_costs_more_than_buying_what_is_needed():
    demand = np.array([60.0, 60.0, 60.0, 60.0])
    assumptions = make_assumptions()
    exact = Commitments(demand.copy(), np.zeros(4, dtype=bool))
    generous = Commitments(demand + 30, np.zeros(4, dtype=bool))

    exact_cost = evaluate_commitments(exact, demand, PRICES, assumptions).total_cost_musd
    generous_cost = evaluate_commitments(generous, demand, PRICES, assumptions).total_cost_musd

    assert generous_cost > exact_cost


def test_perfect_hindsight_is_never_costlier_than_any_fixed_plan():
    demand = np.array([60.0, 90.0, 120.0, 70.0])
    assumptions = make_assumptions(peaking_capacity=30.0)
    forecast = np.array([70.0, 70.0, 70.0, 70.0])
    rule = rule_of_thumb_commitments(forecast, np.array([9, 10, 11, 12]), assumptions)

    floor = perfect_hindsight_outcome(demand, PRICES, assumptions).total_cost_musd
    rule_cost = evaluate_commitments(rule, demand, PRICES, assumptions).total_cost_musd

    assert floor <= rule_cost + 1e-9


def test_rule_of_thumb_adds_a_reserve_caps_at_the_pipeline_and_contracts_winter_peaking():
    assumptions = make_assumptions()
    forecast = np.array([50.0, 90.0, 99.0, 40.0])

    rule = rule_of_thumb_commitments(forecast, np.array([9, 12, 1, 5]), assumptions)

    np.testing.assert_allclose(rule.nominations, [52.5, 94.5, 100.0, 42.0])
    assert rule.peaking_active.tolist() == [False, True, True, False]


def test_stochastic_plan_covers_a_likely_cold_scenario():
    mild = np.array([50.0, 50.0, 50.0, 50.0])
    cold = np.array([50.0, 50.0, 130.0, 50.0])
    assumptions = make_assumptions(
        pipeline_capacity=100.0, peaking_capacity=30.0, peaking_standby_fee_musd=0.1
    )

    plan = solve_supply_plan(np.array([mild, cold, cold, cold]), PRICES, assumptions)

    assert plan.commitments.peaking_active[2]


def test_cyclic_storage_rule_forces_storage_to_end_as_full_as_it_began():
    prices = np.array([10.0, 10.0, 10.0, 10.0])
    demand = np.array([50.0, 50.0, 50.0, 50.0])
    assumptions = make_assumptions(
        storage_capacity=100.0,
        storage_start_fraction=0.5,
        storage_withdrawal_limit_fraction=1.0,
        storage_injection_limit_fraction=1.0,
        require_cyclic_storage=True,
    )

    outcome = solve_supply_plan(demand, prices, assumptions).outcomes[0]

    # Anything withdrawn must be put back, so buying more than demand to refill costs more.
    assert outcome.storage_withdrawn_mmcf == pytest.approx(0, abs=1e-6)
    assert outcome.total_cost_musd == pytest.approx(demand.sum() * 10 / 1000)


def test_fixed_nominations_outside_the_pipeline_limits_are_rejected():
    demand = np.array([60.0, 60.0, 60.0, 60.0])
    too_much = Commitments(np.full(4, 500.0), np.zeros(4, dtype=bool))
    assumptions = make_assumptions(pipeline_min_take_fraction=0.2)
    too_little = Commitments(np.full(4, 5.0), np.zeros(4, dtype=bool))

    with pytest.raises(ValueError, match="between"):
        evaluate_commitments(too_much, demand, PRICES, assumptions)
    with pytest.raises(ValueError, match="between"):
        evaluate_commitments(too_little, demand, PRICES, assumptions)


def test_zero_demand_counts_as_fully_served():
    demand = np.zeros(4)

    outcome = solve_supply_plan(demand, PRICES, make_assumptions()).outcomes[0]

    assert outcome.served_fraction == 1.0


def test_assumptions_scale_with_expected_demand():
    scenarios = np.array([[10.0, 40.0, 20.0], [10.0, 60.0, 20.0]])

    assumptions = assumptions_from_scenarios(scenarios)

    assert assumptions.pipeline_capacity == pytest.approx(0.8 * 50)
    assert assumptions.storage_capacity == pytest.approx(0.12 * 80)
    assert assumptions.peaking_capacity == pytest.approx(0.08 * 50)


# --- Monthly capacities (added in citygate) ---------------------------------------------------


def test_pipeline_capacity_can_differ_by_month():
    demand = np.array([100.0, 100.0, 100.0, 100.0])
    assumptions = make_assumptions(
        pipeline_capacity=np.array([100.0, 40.0, 100.0, 100.0]), contracted_pipeline_capacity=100.0
    )

    plan = solve_supply_plan(demand, PRICES, assumptions)

    assert plan.commitments.nominations[1] <= 40.0 + 1e-6
    assert plan.outcomes[0].unserved_mmcf == pytest.approx(60)


def test_take_or_pay_is_billed_on_contracted_capacity_even_when_it_cannot_be_received():
    demand = np.zeros(4)
    assumptions = make_assumptions(
        pipeline_capacity=np.array([100.0, 10.0, 100.0, 100.0]),
        contracted_pipeline_capacity=100.0,
        pipeline_min_take_fraction=0.3,
        surplus_resale_fraction=0.0,
    )

    plan = solve_supply_plan(demand, PRICES, assumptions)

    assert plan.commitments.nominations[1] <= 10.0 + 1e-6
    assert plan.expected_cost_musd == pytest.approx(4 * 30 * 10 / 1000)


def test_monthly_capacity_without_the_contracted_size_is_rejected():
    with pytest.raises(ValueError, match="contracted_pipeline_capacity"):
        make_assumptions(pipeline_capacity=np.array([100.0, 40.0, 100.0, 100.0]))


def test_a_month_without_peaking_availability_has_no_peaking_volume():
    demand = np.array([100.0, 130.0, 130.0, 100.0])
    assumptions = make_assumptions(
        peaking_capacity=np.array([30.0, 0.0, 30.0, 30.0]), peaking_standby_fee_musd=0.1
    )

    plan = solve_supply_plan(demand, PRICES, assumptions)

    assert plan.commitments.peaking_active.tolist() == [False, False, True, False]
    assert plan.outcomes[0].unserved_mmcf == pytest.approx(30)


def test_storage_that_shrinks_mid_year_stays_feasible_even_when_it_goes_to_zero():
    demand = np.array([50.0, 50.0, 50.0, 50.0])
    assumptions = make_assumptions(
        storage_capacity=np.array([100.0, 0.0, 100.0, 100.0]),
        contracted_storage_capacity=100.0,
        storage_start_fraction=0.8,
    )

    plan = solve_supply_plan(demand, PRICES, assumptions)

    assert plan.outcomes[0].served_fraction == pytest.approx(1)


def test_a_time_limited_solve_returns_a_plan_and_reports_its_gap():
    # How far a solver gets in a fixed time depends on the machine, so this checks the contract
    # (a plan plus a gap in [0, 1]) with a limit long enough to find a plan anywhere.
    rng = np.random.default_rng(1)
    demand = rng.uniform(50, 150, size=(30, 12))
    assumptions = make_assumptions(pipeline_capacity=100.0, peaking_capacity=30.0, storage_capacity=100.0)

    plan = solve_supply_plan(demand, np.full(12, 10.0), assumptions, time_limit_seconds=10.0)

    assert 0 <= plan.relative_gap <= 1
    assert len(plan.outcomes) == 30
