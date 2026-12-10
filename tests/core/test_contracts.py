from datetime import date

import numpy as np
import pandas as pd
import pytest

from citygate.core.contracts import (
    ARTIFACT_KINDS,
    Capacity,
    Citation,
    DemandAdjustment,
    ScenarioSet,
    SupplyTerms,
    plan_months,
)
from citygate.world.fleet import FILED_SUPPLY_TERMS


def test_plan_months_crosses_the_year_end():
    months = plan_months(date(2026, 9, 15))
    assert months[0] == date(2026, 9, 1)
    assert months[4] == date(2027, 1, 1)
    assert months[-1] == date(2027, 8, 1)
    assert len(months) == 12


def test_scenario_set_rejects_a_wrong_shape():
    months = plan_months(date(2026, 9, 1))
    with pytest.raises(ValueError, match="shape"):
        ScenarioSet(
            months=months, weather_years=(2001, 2002),
            residential_mmcf=np.ones((2, 11)), commercial_mmcf=np.ones((2, 12)),
        )


def test_scenario_set_writes_one_row_per_scenario_month():
    months = plan_months(date(2026, 9, 1))
    scenarios = ScenarioSet(
        months=months, weather_years=(2001, 2002),
        residential_mmcf=np.ones((2, 12)), commercial_mmcf=np.full((2, 12), 2.0),
    )
    rows = scenarios.tables()["art_demand_scenarios"]
    assert len(rows) == 24
    np.testing.assert_allclose(scenarios.total_mmcf, 3.0)


def test_capacity_must_be_a_share():
    months = plan_months(date(2026, 9, 1))
    detail = pd.DataFrame(columns=list(Capacity.DETAIL_COLUMNS))
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        Capacity(months=months, pipeline=np.full(12, 1.2), peaking=np.ones(12), storage=np.ones(12),
                 detail=detail)


def test_demand_adjustment_cannot_add_demand():
    months = plan_months(date(2026, 9, 1))
    detail = pd.DataFrame(columns=list(DemandAdjustment.DETAIL_COLUMNS))
    with pytest.raises(ValueError, match="negative"):
        DemandAdjustment(months=months, residential_reduction_mmcf=np.full(12, -1.0), detail=detail)


def test_supply_terms_need_every_filed_term_and_carry_citations():
    terms = SupplyTerms(
        values=FILED_SUPPLY_TERMS,
        citations={"pipeline_capacity_mmcf": Citation("gas-supply-plan", 4, "Contracted resources")},
    )
    rows = terms.tables()["art_supply_terms"].set_index("term")
    assert rows.loc["pipeline_capacity_mmcf", "page"] == 4
    assert set(FILED_SUPPLY_TERMS) == set(SupplyTerms.TERM_NAMES)
    with pytest.raises(ValueError, match="missing"):
        SupplyTerms(values={"pipeline_capacity_mmcf": 1.0}, citations={})


def test_every_artifact_kind_is_registered_once():
    assert len(ARTIFACT_KINDS) == 14
    assert all(kind == cls.KIND for kind, cls in ARTIFACT_KINDS.items())
