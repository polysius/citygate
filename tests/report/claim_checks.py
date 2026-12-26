"""Run the query stored with each claim and compare its answer with the value the brief states."""

from __future__ import annotations

import math

import pandas as pd

from citygate.core.warehouse import Warehouse


def assert_claims_hold(warehouse: Warehouse, claims: pd.DataFrame) -> None:
    assert not claims.empty
    for claim in claims.itertuples():
        result = warehouse.query(claim.sql)
        assert list(result.columns) == ["value"] and len(result) == 1, (claim.claim_id, claim.text)
        actual, expected = result["value"].iloc[0], claim.expected_value
        try:
            holds = math.isclose(float(actual), float(expected), rel_tol=1e-9, abs_tol=1e-9)
        except ValueError:  # a name, not a number
            holds = str(actual) == expected
        assert holds, f"{claim.claim_id} states {expected} but its query answers {actual}: {claim.text}"
