"""Turbine overhauls as a decision of the supply plan.

The assets module says which turbines need an overhaul and by when; the plan picks the month.
"""

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.core.contracts import Capacity, SupplyPlan
from citygate.core.memo import cache_by_content
from citygate.decision.maintenance import Overhaul, OverhaulJob
from citygate.decision.optimisation import Commitments, SupplyAssumptions, solve_supply_plan
from citygate.decision.planning import (
    OPTIMISED,
    OPTIMISED_FIXED_MAINTENANCE,
    OPTIMISED_FIXED_MAINTENANCE_OUT_OF_SAMPLE,
    OPTIMISED_OUT_OF_SAMPLE,
    RULE_OF_THUMB,
    RULE_OF_THUMB_OUT_OF_SAMPLE,
    assumptions_from_terms,
    plan_supply,
)
from citygate.world.fleet import FILED_SUPPLY_TERMS
from tests.decision.test_supply_plan import MONTHS, adjustment, scenario_set, terms

SEPTEMBER, DECEMBER, JANUARY, FEBRUARY, MARCH, AUGUST = 0, 3, 4, 5, 6, 11
WINTER = {DECEMBER, JANUARY, FEBRUARY, MARCH}
MONTH_DAYS = (30, 31, 30, 31, 31, 28, 31, 30, 31, 30, 31, 31)  # September to August
JANUARY_FIRST_DAY = 122  # days from 1 September
FILED_PIPELINE_MMCF = FILED_SUPPLY_TERMS["pipeline_capacity_mmcf"]
UNIT_SHARE = 1 / 12
OVERHAUL_DAYS = 21


def job(
    asset_id: str = "CS-N-1",
    *,
    earliest_month: int = SEPTEMBER,
    latest_month: int = JANUARY,
    rule_start_day: int = JANUARY_FIRST_DAY + 3,
) -> dict:
    """An overhaul the planner would start on 4 January unless told otherwise."""
    return {
        "asset_id": asset_id,
        "resource": "pipeline",
        "share": UNIT_SHARE,
        "duration_days": OVERHAUL_DAYS,
        "earliest_month": earliest_month,
        "latest_month": latest_month,
        "rule_start_day": rule_start_day,
    }


def capacity(*jobs: dict, outages: tuple[tuple[str, int, float], ...] = ()) -> Capacity:
    """``outages`` is a list of (asset_id, month index, share of the month the unit is down)."""
    pipeline = np.ones(12)
    rows = []
    for asset_id, month, lost in outages:
        pipeline[month] -= UNIT_SHARE * lost
        rows.append((asset_id, "pipeline", MONTHS[month], lost, "flood"))
    return Capacity(
        months=MONTHS,
        pipeline=pipeline,
        peaking=np.ones(12),
        storage=np.ones(12),
        detail=pd.DataFrame(rows, columns=list(Capacity.DETAIL_COLUMNS)),
        maintenance=pd.DataFrame(list(jobs), columns=list(Capacity.MAINTENANCE_COLUMNS)),
    )


@pytest.fixture
def gas_monthly(real_gold) -> pd.DataFrame:
    return real_gold.query("SELECT month, citygate_price FROM fct_gas_monthly ORDER BY month")


def _solve_plan(gas_monthly, cap: Capacity, n_years: int) -> SupplyPlan:
    return plan_supply(scenario_set(n=n_years), adjustment(), terms(), cap, gas_monthly, time_limit_seconds=25.0)


# Several tests read the plan for the same overhaul, and solving it takes seconds. The cache solves each
# distinct plan once and hands every test its own copy.
_cached_solve_plan = cache_by_content(_solve_plan)


def plan_with(gas_monthly, cap: Capacity, *, n_years: int = 12) -> SupplyPlan:
    # Every artifact is made with a random id, which would keep two equal capacities from sharing a solve.
    return _cached_solve_plan(gas_monthly, replace(cap, id="overhaul-tests"), n_years)


def cost_of(plan: SupplyPlan, strategy: str) -> float:
    return float(plan.strategies.set_index("strategy").loc[strategy, "expected_cost_musd"])


def pipeline_cap_after(month: int, days: int = OVERHAUL_DAYS) -> float:
    return FILED_PIPELINE_MMCF * (1 - UNIT_SHARE * days / MONTH_DAYS[month])


# --- the optimiser chooses the month --------------------------------------------------------------


def test_an_overhaul_due_in_january_is_brought_forward_out_of_the_winter(gas_monthly):
    plan = plan_with(gas_monthly, capacity(job()))

    scheduled = plan.maintenance.set_index("asset_id").loc["CS-N-1"]
    chosen = MONTHS.index(scheduled["chosen_month"])
    assert chosen not in WINTER and chosen < JANUARY
    assert plan.by_month["pipeline_cap_mmcf"][JANUARY] == pytest.approx(FILED_PIPELINE_MMCF)
    assert plan.by_month["pipeline_cap_mmcf"][chosen] == pytest.approx(pipeline_cap_after(chosen))
    assert (plan.nominations_mmcf <= plan.by_month["pipeline_cap_mmcf"] + 1e-6).all()


def test_the_plan_states_each_chosen_month_beside_its_window(gas_monthly):
    plan = plan_with(gas_monthly, capacity(job(), job("CS-N-2", earliest_month=2, latest_month=JANUARY)))

    scheduled = plan.tables()["art_maintenance_schedule"].set_index("asset_id")
    assert list(scheduled.index) == ["CS-N-1", "CS-N-2"]
    assert (scheduled["earliest_month"] <= scheduled["chosen_month"]).all()
    assert (scheduled["chosen_month"] <= scheduled["latest_month"]).all()
    assert scheduled.loc["CS-N-2", "earliest_month"] == date(2026, 11, 1)
    assert (scheduled["rule_month"] == MONTHS[JANUARY]).all()
    assert scheduled["share"].tolist() == pytest.approx([UNIT_SHARE, UNIT_SHARE])


def test_moving_the_overhaul_costs_less_than_keeping_the_usual_date_in_and_out_of_sample(gas_monthly):
    plan = plan_with(gas_monthly, capacity(job()))

    assert cost_of(plan, OPTIMISED) < cost_of(plan, OPTIMISED_FIXED_MAINTENANCE)
    assert cost_of(plan, OPTIMISED_OUT_OF_SAMPLE) < cost_of(plan, OPTIMISED_FIXED_MAINTENANCE_OUT_OF_SAMPLE)


def test_an_overhaul_is_not_brought_forward_when_no_month_is_cheaper(gas_monthly):
    # A unit due in July: the usual month is already in the off season, so there is nothing to gain.
    july = job(latest_month=10, rule_start_day=sum(MONTH_DAYS[:10]) + 3)

    plan = plan_with(gas_monthly, capacity(july))

    assert plan.maintenance["chosen_month"].tolist() == [MONTHS[10]]


def test_an_overhaul_that_nothing_gains_from_moving_stays_on_its_usual_dates(gas_monthly):
    # Usually started on 20 July, so it runs into August, and both months have pipeline to spare.
    late_july = job(latest_month=10, rule_start_day=sum(MONTH_DAYS[:10]) + 19)

    plan = plan_with(gas_monthly, capacity(late_july))

    caps = plan.by_month["pipeline_cap_mmcf"]
    unit = FILED_PIPELINE_MMCF * UNIT_SHARE
    assert caps[10] == pytest.approx(FILED_PIPELINE_MMCF - unit * 12 / 31)
    assert caps[AUGUST] == pytest.approx(FILED_PIPELINE_MMCF - unit * 9 / 31)


def test_a_window_of_one_month_leaves_the_optimiser_no_choice_of_month(gas_monthly):
    plan = plan_with(gas_monthly, capacity(job(earliest_month=JANUARY)))

    assert plan.maintenance["chosen_month"].tolist() == [MONTHS[JANUARY]]
    assert plan.by_month["pipeline_cap_mmcf"][JANUARY] < FILED_PIPELINE_MMCF


def test_without_maintenance_jobs_the_plan_compares_no_maintenance_strategy(gas_monthly):
    plan = plan_with(gas_monthly, capacity())

    assert plan.maintenance.empty
    assert list(plan.maintenance.columns) == list(SupplyPlan.MAINTENANCE_COLUMNS)
    assert set(plan.strategies["strategy"]) == {
        OPTIMISED, RULE_OF_THUMB, OPTIMISED_OUT_OF_SAMPLE, RULE_OF_THUMB_OUT_OF_SAMPLE,
    }


# --- the rule of thumb keeps the usual date -------------------------------------------------------


def test_the_rule_of_thumb_keeps_the_usual_date_however_wide_the_window(gas_monthly):
    wide = plan_with(gas_monthly, capacity(job()))
    narrow = plan_with(gas_monthly, capacity(job(earliest_month=JANUARY)))

    for strategy in (RULE_OF_THUMB, RULE_OF_THUMB_OUT_OF_SAMPLE):
        assert cost_of(wide, strategy) == pytest.approx(cost_of(narrow, strategy))


def test_the_usual_date_takes_capacity_from_both_months_it_runs_across():
    late_january = job(rule_start_day=JANUARY_FIRST_DAY + 20)

    assumptions = assumptions_from_terms(terms(), capacity(late_january))

    lost = assumptions.maintenance[0].usual.lost_mmcf
    unit = FILED_PIPELINE_MMCF * UNIT_SHARE
    assert lost[JANUARY] == pytest.approx(unit * 11 / 31)
    assert lost[FEBRUARY] == pytest.approx(unit * 10 / 28)
    assert lost.sum() == pytest.approx(lost[JANUARY] + lost[FEBRUARY])


# --- an overhaul beside other outages -------------------------------------------------------------


def test_a_unit_that_is_already_down_all_month_loses_nothing_more_to_its_overhaul(gas_monthly):
    flooded = capacity(job(earliest_month=JANUARY), outages=(("CS-N-1", JANUARY, 1.0),))

    plan = plan_with(gas_monthly, flooded)

    assert plan.by_month["pipeline_cap_mmcf"][JANUARY] == pytest.approx(FILED_PIPELINE_MMCF * (1 - UNIT_SHARE))


def test_an_overhaul_takes_no_more_than_the_part_of_the_month_the_unit_was_still_up(gas_monthly):
    half_down = capacity(job(earliest_month=JANUARY), outages=(("CS-N-1", JANUARY, 0.5),))

    plan = plan_with(gas_monthly, half_down)

    assert plan.by_month["pipeline_cap_mmcf"][JANUARY] >= FILED_PIPELINE_MMCF * (1 - UNIT_SHARE) - 1e-6


def test_the_overhaul_moves_to_the_month_the_unit_is_down_anyway(gas_monthly):
    down_in_december = capacity(job(), outages=(("CS-N-1", DECEMBER, 1.0),))

    plan = plan_with(gas_monthly, down_in_december)

    assert plan.maintenance["chosen_month"].tolist() == [MONTHS[DECEMBER]]


def test_a_job_on_another_resource_is_rejected_rather_than_scheduled_for_free():
    peaking = {**job("LNG-A"), "resource": "peaking"}

    with pytest.raises(ValueError, match="pipeline"):
        assumptions_from_terms(terms(), capacity(peaking))


# --- the take-or-pay rule under a schedule --------------------------------------------------------


def one_job_taking(lost_mmcf: np.ndarray) -> SupplyAssumptions:
    only = Overhaul("CS-N-1", 0, lost_mmcf)
    return SupplyAssumptions(
        pipeline_capacity=100.0,
        storage_capacity=0.0,
        peaking_capacity=0.0,
        pipeline_min_take_fraction=0.5,
        maintenance=(OverhaulJob("CS-N-1", usual=only, choices=(only,)),),
    )


def test_a_month_an_overhaul_leaves_below_the_minimum_take_is_still_billed_for_it():
    assumptions = one_job_taking(np.array([80.0, 0.0]))
    demand = np.array([40.0, 40.0])
    prices = np.array([10.0, 10.0])

    plan = solve_supply_plan(demand, prices, assumptions)

    assert plan.commitments.nominations == pytest.approx([20.0, 50.0])
    bought = (50 + 50) * 10 / 1000
    resold = 10 * 5 / 1000
    unserved = 20 * 60 / 1000
    assert plan.expected_cost_musd == pytest.approx(bought - resold + unserved)


def test_commitments_that_leave_an_overhaul_unscheduled_are_rejected():
    assumptions = one_job_taking(np.array([80.0, 0.0]))
    unscheduled = Commitments(np.array([20.0, 50.0]), np.zeros(2, dtype=bool))

    with pytest.raises(ValueError, match="CS-N-1"):
        solve_supply_plan(np.array([40.0, 40.0]), np.array([10.0, 10.0]), assumptions, fixed=unscheduled)


# --- what the schedule says about the usual date --------------------------------------------------


def test_bringing_an_overhaul_forward_within_its_usual_month_counts_as_moving_it(gas_monthly):
    # Usually started on 26 December, so 15 of its days fall in January.
    late_december = job(earliest_month=DECEMBER, latest_month=DECEMBER, rule_start_day=sum(MONTH_DAYS[:3]) + 25)

    plan = plan_with(gas_monthly, capacity(late_december))

    scheduled = plan.maintenance.iloc[0]
    assert scheduled["chosen_month"] == scheduled["rule_month"] == MONTHS[DECEMBER]
    assert scheduled["rule_start_date"] == date(2026, 12, 26)
    assert not scheduled["kept_usual_date"]
    assert cost_of(plan, OPTIMISED) < cost_of(plan, OPTIMISED_FIXED_MAINTENANCE)


def test_an_overhaul_left_on_its_usual_date_is_stored_as_kept(gas_monthly):
    late_july = job(latest_month=10, rule_start_day=sum(MONTH_DAYS[:10]) + 19)

    plan = plan_with(gas_monthly, capacity(late_july))

    assert plan.maintenance["kept_usual_date"].tolist() == [True]


def test_a_usual_date_that_fits_inside_its_month_is_the_same_as_choosing_that_month(gas_monthly):
    plan = plan_with(gas_monthly, capacity(job(earliest_month=JANUARY)))

    assert plan.maintenance["kept_usual_date"].tolist() == [True]


# --- outcomes of every strategy -------------------------------------------------------------------


def test_every_strategy_stores_one_outcome_per_weather_year_that_gives_its_summary(gas_monthly):
    plan = plan_with(gas_monthly, capacity(job()))

    stored = plan.tables()["art_plan_strategy_outcomes"]
    years = list(scenario_set(n=12).weather_years)
    assert set(stored["strategy"]) == set(plan.strategies["strategy"])
    for row in plan.strategies.itertuples():
        outcomes = stored[stored["strategy"] == row.strategy]
        assert outcomes["weather_year"].tolist() == years
        assert outcomes["total_cost_musd"].mean() == pytest.approx(row.expected_cost_musd)
        assert outcomes["served_fraction"].mean() == pytest.approx(row.served_fraction)


def test_a_held_out_outcome_is_stored_under_the_year_that_was_held_out(gas_monthly):
    plan = plan_with(gas_monthly, capacity(job()))

    stored = plan.strategy_outcomes.set_index(["strategy", "weather_year"])["unserved_mmcf"]
    # A colder year leaves more demand unserved, and keeps doing so when it is the one held out.
    hardest = plan.outcomes.set_index("weather_year")["unserved_mmcf"].idxmax()
    assert stored[OPTIMISED_OUT_OF_SAMPLE].idxmax() == hardest
