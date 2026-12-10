from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.assets import capacity, nodes
from citygate.assets.capacity import build_capacity
from citygate.core.contracts import (
    DEFECT_CLASSES,
    RESOURCES,
    AssetHealth,
    Capacity,
    FloodImpact,
    InspectionFindings,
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
    following = months[index + 1] if index + 1 < len(months) else date(months[-1].year + 1, 1, 1)
    return (following - months[index]).days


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


def first_month_with_loss(result: Capacity, asset_id: str) -> date:
    return lost(result, asset_id).index.min()


def test_an_overhaul_lasts_twenty_one_days_split_across_the_months_it_touches(assets, months, real_gold):
    # Predicted end of life 40 days after as_of (the day before the plan year): the overhaul starts on day 25
    # of the plan year and runs to day 45, so it touches the first and second months.
    result = compute(assets, months, real_gold, ruls={UNIT: 40})

    by_month = lost(result, UNIT)
    assert len(by_month) == 2
    total_days = sum(by_month[m] * days_in(months, months.index(m)) for m in by_month.index)
    assert total_days == pytest.approx(21)
    assert set(result.detail["reason"]) == {"overhaul"}


def test_a_shorter_predicted_remaining_life_moves_the_overhaul_derate_to_an_earlier_month(assets, months, real_gold):
    # Both predictions sit below the model's healthy band, so both schedule an overhaul.
    later = compute(assets, months, real_gold, ruls={UNIT: 100})
    sooner = compute(assets, months, real_gold, ruls={UNIT: 40})

    assert first_month_with_loss(sooner, UNIT) < first_month_with_loss(later, UNIT)
    # Pipeline availability dips in the earlier month only, and the dip moved with the overhaul.
    dip_sooner = int(np.argmin(sooner.pipeline))
    dip_later = int(np.argmin(later.pipeline))
    assert dip_sooner < dip_later


def test_an_end_of_life_beyond_the_plan_year_plans_no_overhaul(assets, months, real_gold):
    result = compute(assets, months, real_gold, ruls={UNIT: 500})

    assert result.detail.empty


def test_a_prediction_in_the_healthy_band_near_the_rul_cap_plans_no_overhaul(assets, months, real_gold):
    # The model is trained on RUL capped at 125, so a prediction near the cap means no datable wear yet.
    at_cap = compute(assets, months, real_gold, ruls={UNIT: 124.0})
    worn = compute(assets, months, real_gold, ruls={UNIT: 60.0})

    assert at_cap.detail.empty
    assert set(worn.detail["reason"]) == {"overhaul"}


def test_a_turbine_predicted_to_fail_now_is_overhauled_from_the_first_day(assets, months, real_gold):
    result = compute(assets, months, real_gold, ruls={UNIT: 0.0})

    assert first_month_with_loss(result, UNIT) == months[0]


# --- floods ----------------------------------------------------------------------------------------------


def test_a_shallow_flood_takes_the_asset_out_for_twenty_days_from_the_start_of_the_storm_month(
    assets, months, real_gold
):
    january = months[4]

    result = compute(assets, months, real_gold, depths={"LNG-A": 0.5}, storm_month=january)

    assert lost(result, "LNG-A").index.tolist() == [january]
    assert lost(result, "LNG-A")[january] == pytest.approx(20 / days_in(months, 4))


def test_a_deep_flood_takes_the_asset_out_for_forty_five_days_into_the_next_month(assets, months, real_gold):
    january = months[4]

    result = compute(assets, months, real_gold, depths={"LNG-A": 1.4}, storm_month=january)

    by_month = lost(result, "LNG-A")
    assert by_month[january] == pytest.approx(1.0)
    assert by_month[months[5]] == pytest.approx((45 - days_in(months, 4)) / days_in(months, 5))


def test_a_flood_below_the_threshold_does_nothing(assets, months, real_gold):
    result = compute(assets, months, real_gold, depths={"LNG-A": 0.29}, storm_month=months[4])

    assert result.detail.empty


def test_a_three_metre_surge_in_january_lowers_peaking_availability_in_january(assets, months, real_gold):
    january = months[4]
    surge = FloodImpact(surge_m=3.0, storm_month=january, frame=flood_depths(assets, 3.0))

    calm = build_capacity(
        assets, months, make_health(real_gold), make_findings(), make_flood()
    )
    stormy = build_capacity(assets, months, make_health(real_gold), make_findings(), surge)

    assert calm.peaking[4] == 1.0
    # LNG-A (60 percent of peaking capacity) is under more than a metre of water: out for 45 days.
    assert stormy.peaking[4] == pytest.approx(0.4)
    assert stormy.peaking[5] == pytest.approx(1 - 0.6 * (45 - days_in(months, 4)) / days_in(months, 5))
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
    assert result.storage[0] < 1.0 and result.pipeline.min() < 1.0
    assert run_context.warehouse.has_table("art_capacity_derates")
    assert [d.id for d in registry.all()] == ["assets.capacity", "assets.health"]
