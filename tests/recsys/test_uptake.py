from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.core.contracts import DemandAdjustment, Recommendations
from citygate.core.plan import plan_year
from citygate.graph.model import NodeRegistry
from citygate.graph.testing import run_node
from citygate.recsys import uptake
from citygate.recsys.domain import in_holdout
from citygate.recsys.nodes import register
from citygate.recsys.synth import true_enrolment_probability
from tests.recsys.conftest import SEED
from tests.timing import stopwatch

THERMS_PER_MMCF = 10_370.0


def descriptions():
    registry = NodeRegistry()
    register(registry)
    return registry.find("recsys.recommend"), registry.find("recsys.uptake")


@pytest.fixture
def program(run_context):
    """Four residential sample customers and one commercial, two offers, and recommendations over them."""
    customers = pd.DataFrame({"customer_id": ["R1", "R2", "R3", "R4", "K1"],
                              "segment": ["residential"] * 4 + ["commercial"]})
    categories = ["air_sealing", "heat_pump_rebate", "commercial_rtu"]
    offers = pd.DataFrame({"offer_id": ["A", "B", "C"], "category": categories,
                           "annual_therm_savings": [100, 400, 1000]})
    run_context.warehouse.replace("dim_customer", customers)
    run_context.warehouse.replace("dim_offer", offers)
    rows = []
    for customer in ("R1", "R2", "R3", "R4"):
        rows += [(customer, "A", 1, 0.2), (customer, "B", 2, 0.1), (customer, "A", 4, 0.9)]  # rank 4 is ignored
    rows += [("K1", "C", 1, 0.5)]
    frame = pd.DataFrame(rows, columns=["customer_id", "offer_id", "rank", "enroll_probability"]).assign(score=0.0)
    return run_context, Recommendations(frame=frame, metrics=pd.DataFrame(
        columns=list(Recommendations.METRIC_COLUMNS)))


def run_uptake(program, **inputs) -> DemandAdjustment:
    run, recommendations = program
    _, node = descriptions()
    return run_node(node, run, {"recommendations": recommendations, **inputs})["adjustment"]


def test_zero_uptake_scale_removes_nothing_in_any_month(program):
    adjustment = run_uptake(program, uptake_scale=0.0)
    assert (adjustment.residential_reduction_mmcf == 0).all()
    assert (adjustment.detail["expected_enrollments"] == 0).all()


def test_doubling_uptake_scale_doubles_the_reduction(program):
    one = run_uptake(program, uptake_scale=1.0).residential_reduction_mmcf
    two = run_uptake(program, uptake_scale=2.0).residential_reduction_mmcf
    assert one.sum() > 0
    assert np.allclose(two, 2 * one)


def test_reduction_is_largest_in_the_coldest_months(program):
    adjustment = run_uptake(program)
    months = adjustment.months
    reduction = adjustment.residential_reduction_mmcf
    peak = months[int(np.argmax(reduction))]
    assert peak.month in (1, 2, 3)  # enrolments are still arriving, so late winter saves as much as January
    summer = [r for m, r in zip(months, reduction, strict=True) if m.month in (6, 7, 8)]
    assert max(summer) < 0.1 * reduction.max()
    assert (reduction >= 0).all()


def test_reduction_matches_a_hand_calculation(program):
    run, _ = program
    adjustment = run_uptake(program)
    population = run.warehouse.query(
        "SELECT residential_customers FROM dim_customer_counts ORDER BY year DESC LIMIT 1").iloc[0, 0] / 4
    # Top 3 of each residential customer shown offers: A at 0.2 and B at 0.1, three customers (R2 is held out).
    annual_therms = 3 * (0.2 * 100 + 0.1 * 400) * population
    weather = run.warehouse.query("SELECT date, hdd65 FROM fct_weather_daily")
    weights = uptake.hdd_weights(plan_year(run.warehouse), uptake.normal_year_hdd(weather))
    expected_last_month = annual_therms * weights[-1] / THERMS_PER_MMCF  # every enrolment is in force by August
    assert adjustment.residential_reduction_mmcf[-1] == pytest.approx(expected_last_month)
    assert adjustment.detail["expected_enrollments"].sum() == pytest.approx(3 * (0.2 + 0.1) * population)
    first_month = annual_therms / 12 * weights[0] / THERMS_PER_MMCF
    assert adjustment.residential_reduction_mmcf[0] == pytest.approx(first_month)


def test_enrolments_arrive_evenly_over_the_whole_plan_year(program):
    arrivals = run_uptake(program).detail.groupby("month")["expected_enrollments"].sum()
    assert len(arrivals) == 12
    assert arrivals.iloc[0] > 0
    assert np.allclose(arrivals, arrivals.iloc[0])


def test_commercial_customers_do_not_reduce_residential_demand(program):
    run, recommendations = program
    adjustment = run_uptake(program)
    assert "commercial_rtu" not in set(adjustment.detail["offer_category"])
    frame = recommendations.frame
    boosted = frame.assign(enroll_probability=np.where(frame["customer_id"] == "K1", 0.99, frame["enroll_probability"]))
    same = run_uptake((run, Recommendations(frame=boosted, metrics=recommendations.metrics)))
    assert np.allclose(same.residential_reduction_mmcf, adjustment.residential_reduction_mmcf)


def test_customers_in_the_holdout_are_never_shown_offers_so_save_nothing(program):
    # R2 falls in the hash holdout the lift is measured against, so the programs never reach R2.
    run, recommendations = program
    assert in_holdout(["R2"])[0] and not in_holdout(["R1", "R3", "R4"]).any()
    adjustment = run_uptake(program)
    frame = recommendations.frame
    boosted = frame.assign(enroll_probability=np.where(frame["customer_id"] == "R2", 0.99, frame["enroll_probability"]))
    same = run_uptake((run, Recommendations(frame=boosted, metrics=recommendations.metrics)))
    assert np.allclose(same.residential_reduction_mmcf, adjustment.residential_reduction_mmcf)


def test_more_likely_enrolment_removes_more_demand(program):
    run, recommendations = program
    base = run_uptake(program).residential_reduction_mmcf.sum()
    likelier = recommendations.frame.assign(enroll_probability=recommendations.frame["enroll_probability"] * 1.5)
    more = run_uptake((run, Recommendations(frame=likelier, metrics=recommendations.metrics)))
    assert more.residential_reduction_mmcf.sum() == pytest.approx(1.5 * base)


def test_detail_lists_every_plan_month_for_every_category(program):
    adjustment = run_uptake(program)
    assert tuple(adjustment.detail["month"].unique()) == adjustment.months
    assert set(adjustment.detail["offer_category"]) == {"air_sealing", "heat_pump_rebate"}
    assert len(adjustment.months) == 12 and isinstance(adjustment.months[0], date)


def test_uptake_runs_inside_the_time_budget(program):
    with stopwatch() as timing:
        run_uptake(program)
    # Uptake took 0.05 s of CPU. 3 times that is small enough for one garbage collection to fail it,
    # so the budget is 1 s.
    assert timing.cpu_seconds < 1


def test_estimated_uptake_lands_near_what_the_simulator_would_cause(world, full_result):
    """The estimate rests on about 20 enrolments in the holdout, so counting noise alone moves it by about
    a fifth of its size. The tolerance is two of those, and seed 7 sits 13% below the truth.
    """
    customers, _, _ = world
    shown = uptake.shown_offers(full_result.recommendations, customers)
    truth = true_enrolment_probability(SEED, shown).sum()

    assert shown["enroll_probability"].sum() == pytest.approx(truth, rel=0.4)
