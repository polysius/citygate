from calendar import monthrange
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from citygate.assets import capacity, nodes
from citygate.assets.capacity import build_capacity
from citygate.assets.data import DAYS_PER_CYCLE
from citygate.assets.health import predict_health
from citygate.assets.preprocess import RUL_CAP
from citygate.core.contracts import (
    DEFECT_CLASSES,
    EVERY_SITE,
    RESOURCES,
    AssetHealth,
    Capacity,
    FloodImpact,
    InspectionFindings,
    SurgeFlood,
)
from citygate.core.plan import as_of, plan_year
from citygate.graph.model import NodeRegistry
from citygate.graph.testing import run_node
from citygate.hazard.storm import flood_depths
from citygate.world.fleet import compressor_unit_ids, fleet_frame

# A predicted end of life well past the plan year, so no overhaul falls inside it.
FAR_FUTURE_RUL = 1000.0
UNIT = "CS-N-1"
UNIT_SHARE = 1 / 12


@pytest.fixture
def months(real_gold):
    return plan_year(real_gold)


@pytest.fixture
def assets():
    return fleet_frame()


def days_in(months, index):
    return monthrange(months[index].year, months[index].month)[1]


def make_health(real_gold, ruls=None, alerts=()):
    ruls = ruls or {}
    frame = pd.DataFrame({
        "asset_id": compressor_unit_ids(),
        "predicted_rul_cycles": [ruls.get(u, FAR_FUTURE_RUL) for u in compressor_unit_ids()],
        "anomaly_score": 0.4,
        "is_alert": [u in alerts for u in compressor_unit_ids()],
    })
    metrics = pd.DataFrame({"model": ["gradient_boosting"], "rmse": [10.0], "nasa_score": [100.0]})
    return AssetHealth(as_of=as_of(real_gold), frame=frame, metrics=metrics)


def make_findings(photos=()):
    """``photos`` is a list of (asset_id, predicted_class, confidence)."""
    frame = pd.DataFrame(
        [(f"img{i}", asset, cls, conf) for i, (asset, cls, conf) in enumerate(photos)],
        columns=list(InspectionFindings.COLUMNS),
    )
    metrics = pd.DataFrame({"embedder": ["x"], "recall_at_1": [1.0], "mean_ap": [1.0]})
    return InspectionFindings(frame=frame, metrics=metrics)


def make_flood(depths=None, surge_m=0.0, storm_month=None):
    depths = depths or {}
    frame = pd.DataFrame({
        "asset_id": fleet_frame()["asset_id"],
        "max_depth_m": [depths.get(a, 0.0) for a in fleet_frame()["asset_id"]],
    })
    return FloodImpact(surge_m=surge_m, storm_month=storm_month, frame=frame)


def compute(assets, months, real_gold, *, ruls=None, alerts=(), photos=(), depths=None, storm_month=None):
    return build_capacity(
        assets, months, make_health(real_gold, ruls, alerts), make_findings(photos),
        make_flood(depths, surge_m=3.0 if depths else 0.0, storm_month=storm_month),
    )


def lost(result: Capacity, asset_id: str) -> pd.Series:
    """The asset's lost fraction in each plan month, summed over reasons."""
    rows = result.detail[result.detail["asset_id"] == asset_id]
    return rows.groupby("month")["lost_fraction"].sum()


# --- nothing wrong -------------------------------------------------------------------------------


def test_all_clean_no_alert_no_surge_leaves_every_resource_fully_available(assets, months, real_gold):
    clean = [(a, "clean", 0.95) for a in assets["asset_id"]]

    result = compute(assets, months, real_gold, photos=clean)

    for resource in RESOURCES:
        assert np.array_equal(result.available(resource), np.ones(12))
    assert result.detail.empty
    assert list(result.detail.columns) == list(Capacity.DETAIL_COLUMNS)


# --- inspection findings ----------------------------------------------------------------------------


def test_a_crack_on_a_compressor_unit_lowers_pipeline_availability_in_the_first_month_by_its_share(
    assets, months, real_gold
):
    cracked = compute(assets, months, real_gold, photos=[(UNIT, "crack", 0.9)])

    expected = UNIT_SHARE * 30 / days_in(months, 0)
    assert cracked.pipeline[0] == pytest.approx(1 - expected)
    # A 30-day repair spills into the second month only when the first has fewer days than that.
    assert cracked.pipeline[1] == pytest.approx(1 - UNIT_SHARE * max(30 - days_in(months, 0), 0) / days_in(months, 1))
    assert np.array_equal(cracked.peaking, np.ones(12))
    assert np.array_equal(cracked.storage, np.ones(12))


@pytest.mark.parametrize("defect_class", DEFECT_CLASSES)
def test_each_defect_class_costs_its_repair_days_from_the_start_of_the_plan_year(
    assets, months, real_gold, defect_class
):
    result = compute(assets, months, real_gold, photos=[("LNG-B", defect_class, 0.9)])

    days_down = lost(result, "LNG-B").sum() * days_in(months, 0)
    assert days_down == pytest.approx(capacity.REPAIR_DAYS[defect_class])


def test_the_repair_table_is_the_one_in_the_brief():
    assert capacity.REPAIR_DAYS == {
        "clean": 0, "coating_loss": 3, "pitting": 7, "corrosion": 14, "hotspot": 10, "crack": 30,
    }


def test_a_finding_below_half_confidence_costs_a_two_day_reinspection_instead(assets, months, real_gold):
    result = compute(assets, months, real_gold, photos=[(UNIT, "crack", 0.49)])

    rows = result.detail[result.detail["asset_id"] == UNIT]
    assert list(rows["reason"]) == ["reinspection"]
    assert rows["lost_fraction"].iloc[0] == pytest.approx(2 / days_in(months, 0))


def test_an_asset_with_several_findings_is_down_for_the_longest_repair(assets, months, real_gold):
    photos = [(UNIT, "coating_loss", 0.9), (UNIT, "corrosion", 0.8), (UNIT, "pitting", 0.9)]

    result = compute(assets, months, real_gold, photos=photos)

    assert lost(result, UNIT).sum() * days_in(months, 0) == pytest.approx(14)


def test_a_repair_names_its_defect_in_the_detail_rows(assets, months, real_gold):
    result = compute(assets, months, real_gold, photos=[("STOR-1", "hotspot", 0.9)])

    assert set(result.detail["reason"]) == {"inspection:hotspot"}
    assert set(result.detail["resource"]) == {"storage"}


# --- anomaly alerts ------------------------------------------------------------------------------------


def test_an_anomaly_alert_is_a_three_day_inspection_outage_at_the_start_of_the_plan_year(assets, months, real_gold):
    result = compute(assets, months, real_gold, alerts={UNIT})

    rows = result.detail[result.detail["asset_id"] == UNIT]
    assert list(rows["reason"]) == ["anomaly_alert"]
    assert rows["month"].iloc[0] == months[0]
    assert rows["lost_fraction"].iloc[0] == pytest.approx(3 / days_in(months, 0))
    assert result.pipeline[0] == pytest.approx(1 - UNIT_SHARE * 3 / days_in(months, 0))


# --- overhauls -----------------------------------------------------------------------------------------


def jobs(result: Capacity) -> pd.DataFrame:
    return result.maintenance.set_index("asset_id")


def day_of(months, month_index: int) -> int:
    """The day of the plan year on which a plan month starts."""
    return sum(days_in(months, m) for m in range(month_index))


def rule_month(result: Capacity, asset_id: str) -> int:
    return int(jobs(result).loc[asset_id, "latest_month"])


def test_an_overhaul_with_slack_is_a_maintenance_job_and_not_a_fixed_derate(assets, months, real_gold):
    # 40 cycles is 160 days after as_of (the day before the plan year), so the unit fails on day 159 of the
    # plan year. The planner's usual start, 14 days before that, is day 145: in January.
    result = compute(assets, months, real_gold, ruls={UNIT: 40})

    assert result.detail.empty
    assert np.array_equal(result.pipeline, np.ones(12))
    job = jobs(result).loc[UNIT]
    assert job["resource"] == "pipeline"
    assert job["share"] == pytest.approx(UNIT_SHARE)
    assert job["duration_days"] == 21
    assert job["rule_start_day"] == 145
    assert (job["earliest_month"], job["latest_month"]) == (0, 4)


def test_a_shorter_predicted_remaining_life_closes_the_overhaul_window_earlier(assets, months, real_gold):
    later = compute(assets, months, real_gold, ruls={UNIT: 80})
    sooner = compute(assets, months, real_gold, ruls={UNIT: 40})

    assert rule_month(sooner, UNIT) < rule_month(later, UNIT)


def test_an_overhaul_window_can_close_in_every_month_of_the_plan_year(assets, months, real_gold):
    reached = set()
    for rul in range(RUL_CAP):
        reached.update(compute(assets, months, real_gold, ruls={UNIT: rul}).maintenance["latest_month"])

    assert reached == set(range(len(months)))


def test_the_window_never_closes_after_the_usual_start_date(assets, months, real_gold):
    for rul in range(4, RUL_CAP):
        result = compute(assets, months, real_gold, ruls={UNIT: rul})
        for job in result.maintenance.itertuples():
            assert day_of(months, job.latest_month) <= job.rule_start_day < day_of(months, job.latest_month + 1)


def test_the_overhauled_units_are_the_ones_that_truly_fail_inside_the_plan_year(
    assets, months, real_gold, trained, current, written_fleet
):
    _, truth = written_fleet
    plan_days = sum(days_in(months, m) for m in range(len(months)))
    health = make_health(real_gold)
    health = AssetHealth(as_of=health.as_of, frame=predict_health(trained, current), metrics=health.metrics)

    result = build_capacity(assets, months, health, make_findings(), make_flood())

    fixed = set(result.detail.loc[result.detail["reason"] == "overhaul", "asset_id"])
    overhauled = fixed | set(result.maintenance["asset_id"])
    true_end_of_life = truth.set_index("unit_id")["true_rul_cycles"] * DAYS_PER_CYCLE
    # A prediction can be off by a couple of months, so units failing close to the year's end may go either way.
    margin = 60
    assert set(true_end_of_life[true_end_of_life <= plan_days - margin].index) <= overhauled
    assert overhauled <= set(true_end_of_life[true_end_of_life <= plan_days + margin].index)
    assert 0 < len(overhauled) < len(truth)


def test_an_end_of_life_beyond_the_plan_year_plans_no_overhaul(assets, months, real_gold):
    result = compute(assets, months, real_gold, ruls={UNIT: 500})

    assert result.detail.empty
    assert result.maintenance.empty
    assert list(result.maintenance.columns) == list(Capacity.MAINTENANCE_COLUMNS)


def test_a_prediction_in_the_healthy_band_near_the_rul_cap_plans_no_overhaul(assets, months, real_gold):
    # The model is trained on RUL capped at 125, so a prediction near the cap means no datable wear yet.
    at_cap = compute(assets, months, real_gold, ruls={UNIT: 124.0})
    worn = compute(assets, months, real_gold, ruls={UNIT: 60.0})

    assert at_cap.detail.empty and at_cap.maintenance.empty
    assert list(worn.maintenance["asset_id"]) == [UNIT]


@pytest.mark.parametrize("predicted_rul", [0, 1, 3])
def test_a_unit_at_end_of_life_is_overhauled_from_the_first_day_as_a_fixed_outage(
    assets, months, real_gold, predicted_rul
):
    result = compute(assets, months, real_gold, ruls={UNIT: predicted_rul})

    assert result.maintenance.empty
    assert set(result.detail["reason"]) == {"overhaul"}
    by_month = lost(result, UNIT)
    assert by_month.index.min() == months[0]
    total_days = sum(by_month[m] * days_in(months, months.index(m)) for m in by_month.index)
    assert total_days == pytest.approx(capacity.OVERHAUL_DAYS)


def test_a_unit_with_a_single_day_of_slack_has_a_job_that_must_start_in_the_first_month(
    assets, months, real_gold
):
    result = compute(assets, months, real_gold, ruls={UNIT: 4})

    job = jobs(result).loc[UNIT]
    assert (job["rule_start_day"], job["earliest_month"], job["latest_month"]) == (1, 0, 0)


# --- floods ----------------------------------------------------------------------------------------------


def test_a_flood_at_the_shallow_threshold_takes_the_asset_out_for_twenty_days_from_the_start_of_the_storm_month(
    assets, months, real_gold
):
    january = months[4]

    result = compute(assets, months, real_gold, depths={"LNG-A": 0.3}, storm_month=january)

    assert lost(result, "LNG-A").index.tolist() == [january]
    assert lost(result, "LNG-A")[january] == pytest.approx(20 / days_in(months, 4))


def test_a_metre_of_water_takes_the_asset_out_for_forty_five_days_into_the_next_month(assets, months, real_gold):
    january = months[4]

    result = compute(assets, months, real_gold, depths={"LNG-A": 1.0}, storm_month=january)

    by_month = lost(result, "LNG-A")
    assert by_month[january] == pytest.approx(1.0)
    assert by_month[months[5]] == pytest.approx((45 - days_in(months, 4)) / days_in(months, 5))


def test_deeper_water_never_shortens_the_outage_and_two_metres_more_lasts_longer(assets, months, real_gold):
    def days_out(depth: float) -> float:
        result = compute(assets, months, real_gold, depths={"LNG-A": depth}, storm_month=months[0])
        return float((lost(result, "LNG-A") * [days_in(months, m) for m in range(len(lost(result, "LNG-A")))]).sum())

    depths = [0.3, 0.6, 1.0, 1.1, 1.5, 2.0, 2.1, 3.0, 4.0]
    outages = [days_out(d) for d in depths]

    assert outages == sorted(outages)
    assert days_out(2.1) > days_out(1.1)  # a 3 m surge leaves about 2.1 m at LNG-A, a 2 m surge about 1.1 m
    assert days_out(4.0) == days_out(3.0)  # restoration time levels off


def test_a_flood_below_the_threshold_does_nothing(assets, months, real_gold):
    result = compute(assets, months, real_gold, depths={"LNG-A": 0.29}, storm_month=months[4])

    assert result.detail.empty


def test_a_three_metre_surge_in_january_takes_the_estuary_plant_out_through_february(assets, months, real_gold):
    january, february = months[4], months[5]
    surge = FloodImpact(surge_m=3.0, storm_month=january, frame=flood_depths(assets, 3.0))

    calm = build_capacity(
        assets, months, make_health(real_gold), make_findings(), make_flood()
    )
    stormy = build_capacity(assets, months, make_health(real_gold), make_findings(), surge)

    assert calm.peaking[4] == 1.0
    # LNG-A (60 percent of peaking capacity) is under more than two metres of water: out for over 90 days.
    assert stormy.peaking[4] == pytest.approx(0.4)
    assert stormy.peaking[5] == pytest.approx(0.4)
    assert lost(stormy, "LNG-A")[february] == pytest.approx(1.0)
    assert np.array_equal(stormy.pipeline, calm.pipeline)


# --- rules together ----------------------------------------------------------------------------------------


def test_a_day_with_two_reasons_is_charged_once(assets, months, real_gold):
    # The crack repair covers the first 30 days, which include the three alert days.
    both = compute(assets, months, real_gold, photos=[(UNIT, "crack", 0.9)], alerts={UNIT})
    crack_only = compute(assets, months, real_gold, photos=[(UNIT, "crack", 0.9)])

    assert np.array_equal(both.pipeline, crack_only.pipeline)
    assert set(both.detail["reason"]) == {"inspection:crack"}


def test_availability_never_goes_below_zero_or_above_one(assets, months, real_gold):
    everything = [(a, "crack", 0.9) for a in assets["asset_id"]]
    depths = dict.fromkeys(assets["asset_id"], 2.0)

    result = compute(assets, months, real_gold, photos=everything, depths=depths, storm_month=months[0])

    for resource in RESOURCES:
        assert ((result.available(resource) >= 0) & (result.available(resource) <= 1)).all()
    assert result.pipeline[0] == 0.0


def test_assets_the_warehouse_does_not_know_are_rejected(assets, months, real_gold):
    with pytest.raises(ValueError, match="CS-X-9"):
        compute(assets, months, real_gold, photos=[("CS-X-9", "crack", 0.9)])


# --- the node ----------------------------------------------------------------------------------------------------


def test_the_capacity_node_sets_a_capacity_and_the_detail_table(run_context):
    registry = NodeRegistry()
    nodes.register(registry)
    description = registry.find("assets.capacity")
    inputs = {
        "health": make_health(run_context.warehouse, {UNIT: 60.0}),
        "findings": make_findings([("STOR-1", "pitting", 0.9)]),
        "flood": make_flood(),
    }

    result = run_node(description, run_context, inputs)["capacity"]

    assert isinstance(result, Capacity)
    assert result.months == plan_year(run_context.warehouse)
    assert result.storage[0] < 1.0
    assert list(result.maintenance["asset_id"]) == [UNIT]
    assert run_context.warehouse.has_table("art_capacity_derates")
    assert run_context.warehouse.has_table("art_maintenance_jobs")
    assert [d.id for d in registry.all()] == ["assets.capacity", "assets.health"]


# --- flood risk ----------------------------------------------------------------------------------


def make_risk(months, states):
    """A base run's flood impact: no certain storm, and ``states`` of (surge_m, probability, depths) in January."""
    surge_states = tuple(
        SurgeFlood(surge_m, probability, make_flood(depths).frame) for surge_m, probability, depths in states
    )
    return replace(make_flood(), risk_month=months[4], surge_states=surge_states)


def test_each_surge_state_has_its_own_capacity_and_the_base_stays_dry(assets, months, real_gold):
    flood = make_risk(months, [(0.0, 0.9, {}), (3.0, 0.1, {"LNG-A": 2.0})])
    result = build_capacity(assets, months, make_health(real_gold), make_findings(), flood)

    calm, surged = result.surge_states
    assert (calm.probability, surged.probability) == (0.9, 0.1)
    assert np.array_equal(result.peaking, np.ones(12))
    assert np.array_equal(calm.capacity.peaking, result.peaking)
    assert surged.capacity.peaking[4] == pytest.approx(1 - 0.6)
    assert np.array_equal(result.without_flood.peaking, np.ones(12))


def test_a_certain_storm_is_the_only_state_and_is_measured_against_the_dry_capacity(assets, months, real_gold):
    frame = make_flood({"LNG-A": 2.0}).frame
    flood = FloodImpact(
        surge_m=3.0, storm_month=months[4], frame=frame,
        risk_month=months[4], surge_states=(SurgeFlood(3.0, 1.0, frame),),
    )
    result = build_capacity(assets, months, make_health(real_gold), make_findings(), flood)

    (certain,) = result.surge_states
    assert result.peaking[4] == pytest.approx(0.4)
    assert np.array_equal(certain.capacity.peaking, result.peaking)
    assert result.without_flood.peaking[4] == 1.0


def test_the_surge_states_table_lists_each_state_with_its_probability_and_capacity_loss(assets, months, real_gold):
    flood = make_risk(months, [(0.0, 0.9, {}), (3.0, 0.1, {"LNG-A": 2.0})])
    table = build_capacity(assets, months, make_health(real_gold), make_findings(), flood).tables()[
        "art_capacity_surge_states"
    ]
    january = table[table["month"] == months[4]].set_index("surge_m")
    assert january.loc[3.0, "probability"] == 0.1
    assert january.loc[3.0, "peaking_lost"] == pytest.approx(0.6)
    assert january.loc[0.0, "peaking_lost"] == 0.0


# --- protecting a site from flood ------------------------------------------------------------------


def make_two_surges(months):
    """LNG-B floods at 2 m and up, LNG-A only at 3 m; no other site floods."""
    return make_risk(months, [(0.0, 0.9, {}), (2.0, 0.07, {"LNG-B": 1.0}), (3.0, 0.03, {"LNG-A": 2.0, "LNG-B": 2.0})])


def test_each_flooded_site_and_then_every_site_gets_the_capacity_with_it_protected(assets, months, real_gold):
    result = build_capacity(assets, months, make_health(real_gold), make_findings(), make_two_surges(months))

    protections = {p.asset_id: p for p in result.protections}

    assert list(protections) == ["LNG-A", "LNG-B", EVERY_SITE]  # a site that never floods gets none
    assert protections["LNG-A"].resource == "peaking"
    assert protections[EVERY_SITE].resource is None


def test_protecting_a_site_removes_its_flood_outage_and_no_other(assets, months, real_gold):
    result = build_capacity(assets, months, make_health(real_gold), make_findings(), make_two_surges(months))

    only_a = next(p.capacity for p in result.protections if p.asset_id == "LNG-A")
    _, two_metres, three_metres = only_a.surge_states
    _, base_two_metres, base_three_metres = result.surge_states

    assert np.array_equal(two_metres.capacity.peaking, base_two_metres.capacity.peaking)
    assert lost(three_metres.capacity, "LNG-A").empty
    assert lost(three_metres.capacity, "LNG-B").equals(lost(base_three_metres.capacity, "LNG-B"))


def test_protecting_every_site_leaves_every_surge_state_with_the_flood_free_capacity(assets, months, real_gold):
    result = build_capacity(assets, months, make_health(real_gold), make_findings(), make_two_surges(months))

    every_site = result.protections[-1].capacity

    for state in every_site.surge_states:
        for resource in RESOURCES:
            assert np.array_equal(state.capacity.available(resource), result.without_flood.available(resource))


def test_a_surge_with_no_chance_gives_no_site_a_protection(assets, months, real_gold):
    flood = make_risk(months, [(0.0, 1.0, {}), (3.0, 0.0, {"LNG-A": 2.0})])

    result = build_capacity(assets, months, make_health(real_gold), make_findings(), flood)

    assert [p.asset_id for p in result.protections] == [EVERY_SITE]
