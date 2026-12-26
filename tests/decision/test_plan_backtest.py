"""Plans for past plan years of a made-up gas system, costed on the years that followed."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.core.contracts import Capacity, SupplyTerms, SurgeCapacity, plan_months
from citygate.decision.optimisation import solve_supply_plan
from citygate.decision.plan_backtest import (
    COLUMNS,
    OPTIMISED_TRENDED,
    CurrentSystem,
    actual_prices,
    plan_backtest,
    plan_past_year,
)
from citygate.decision.planning import OPTIMISED, RULE_OF_THUMB
from citygate.forecast.scenario_backtest import actual_monthly_sendout

PLAN_STARTS = [date(2023, 9, 1), date(2024, 9, 1)]
STRATEGIES = [OPTIMISED, OPTIMISED_TRENDED, RULE_OF_THUMB]
CANDIDATES = ["hdd_regression"]
WEATHER_YEARS = 10


@pytest.fixture(scope="module")
def world():
    """Send-out that follows degree days exactly, in a climate that loses degree days every year."""
    days = pd.date_range("2000-01-01", "2025-08-31", freq="D")
    seasonal = 20 + 20 * np.cos(2 * np.pi * (days.day_of_year - 15) / 365.25)
    hdd = pd.Series((1 - 0.01 * (days.year - 2000)) * seasonal, index=days, name="hdd65")
    by_sector = pd.DataFrame({"residential": 100 + 10 * hdd, "commercial": 50 + 5 * hdd})
    weather = pd.DataFrame({"tavg_f": 65 - hdd, "hdd65": hdd})
    months = pd.date_range("2015-01-01", "2025-08-01", freq="MS")
    gas_monthly = pd.DataFrame({"month": months.date, "citygate_price": 5.0 + months.month / 4})
    return by_sector, weather, gas_monthly


@pytest.fixture(scope="module")
def system():
    months = plan_months(date(2026, 9, 1))
    full = np.ones(12)
    shares = {
        "months": months,
        "peaking": full,
        "storage": full,
        "detail": pd.DataFrame(columns=list(Capacity.DETAIL_COLUMNS)),
    }
    no_storm = Capacity(pipeline=full, **shares)
    flooded = Capacity(pipeline=np.where(np.arange(12) >= 4, 0.5, 1.0), **shares)
    capacity = Capacity(
        pipeline=full, **shares,
        surge_states=(SurgeCapacity(0.0, 0.9, no_storm), SurgeCapacity(3.0, 0.1, flooded)),
        risk_month=months[4],
        without_flood=no_storm,
    )
    terms = SupplyTerms(
        values={
            "pipeline_capacity_mmcf": 14_000.0,
            "storage_capacity_mmcf": 4_000.0,
            "peaking_capacity_mmcf": 3_000.0,
            "pipeline_min_take_fraction": 0.3,
            "storage_injection_fee_per_mcf": 0.15,
            "storage_withdrawal_fee_per_mcf": 0.1,
            "peaking_price_multiple": 2.0,
            "peaking_standby_fee_musd": 1.0,
            "unserved_penalty_per_mcf": 60.0,
            "surplus_resale_fraction": 0.5,
        },
        citations={},
    )
    return CurrentSystem(terms, capacity, demand_reduction_mmcf=np.full(12, 100.0))


@pytest.fixture(scope="module")
def backtest(world, system):
    return plan_backtest(*world, PLAN_STARTS, CANDIDATES, system, weather_year_count=WEATHER_YEARS)


def _plans(world, system, plan_start):
    return plan_past_year(*world, plan_start, CANDIDATES, system, weather_year_count=WEATHER_YEARS).strategies


def test_the_table_has_one_row_per_plan_year_and_strategy(backtest):
    assert list(backtest.columns) == list(COLUMNS)
    assert backtest[["plan_start", "strategy"]].to_numpy().tolist() == [
        [start, name] for start in PLAN_STARTS for name in STRATEGIES
    ]


def test_a_plan_sees_no_data_from_its_own_plan_year(world, system):
    start = PLAN_STARTS[0]
    by_sector, weather, gas_monthly = (frame.copy() for frame in world)
    by_sector.loc[by_sector.index >= pd.Timestamp(start)] *= 3
    weather.loc[weather.index >= pd.Timestamp(start)] += 20
    gas_monthly.loc[pd.to_datetime(gas_monthly["month"]) >= pd.Timestamp(start), "citygate_price"] = 99.0

    before = _plans(world, system, start)
    after = _plans((by_sector, weather, gas_monthly), system, start)

    for name in STRATEGIES:
        np.testing.assert_allclose(after[name].commitments.nominations, before[name].commitments.nominations)
        np.testing.assert_array_equal(after[name].commitments.peaking_active, before[name].commitments.peaking_active)


def test_each_row_costs_the_plans_fixed_commitments_on_the_actual_year_without_a_surge(world, system, backtest):
    by_sector, _, gas_monthly = world
    start = PLAN_STARTS[1]
    months = plan_months(start)
    actual = system.less_programs(actual_monthly_sendout(by_sector, months))
    prices, _ = actual_prices(gas_monthly, months)
    assumptions = system.no_surge_assumptions()
    assert not assumptions.surge_states

    rows = backtest[backtest["plan_start"] == start].set_index("strategy")
    for name, plan in _plans(world, system, start).items():
        costed = solve_supply_plan(actual, prices, assumptions, fixed=plan.commitments)
        assert rows.loc[name, "realised_cost_musd"] == pytest.approx(costed.expected_cost_musd)


def test_the_trended_plan_buys_less_in_a_warming_world(world, system):
    plans = _plans(world, system, PLAN_STARTS[1])

    assert plans[OPTIMISED_TRENDED].commitments.nominations.sum() < plans[OPTIMISED].commitments.nominations.sum()


def test_an_unpublished_price_is_interpolated_and_counted(world):
    gas_monthly = world[2].copy()
    gas_monthly.loc[gas_monthly["month"] == date(2024, 3, 1), "citygate_price"] = np.nan

    prices, filled = actual_prices(gas_monthly, plan_months(date(2023, 9, 1)))

    assert filled == 1
    assert prices[6] == pytest.approx((5.5 + 6.0) / 2)
