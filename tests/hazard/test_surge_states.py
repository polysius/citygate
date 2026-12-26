"""The storm-surge states the plan weighs, and how the flood-risk scale moves their probabilities."""

import numpy as np
import pytest

from citygate.hazard.storm import SURGE_STATE_PROBABILITIES, flood_depths, surge_state_probabilities
from citygate.world.fleet import fleet_frame


def test_the_states_are_no_surge_and_every_listed_surge_and_their_probabilities_sum_to_one():
    states = surge_state_probabilities(1.0)
    assert set(states) == {0.0, *SURGE_STATE_PROBABILITIES}
    assert sum(states.values()) == pytest.approx(1.0)
    assert states[0.0] > max(SURGE_STATE_PROBABILITIES.values())


def test_the_scale_multiplies_every_surge_and_zero_means_no_flood_risk():
    assert surge_state_probabilities(2.0)[3.0] == pytest.approx(2 * SURGE_STATE_PROBABILITIES[3.0])
    no_risk = surge_state_probabilities(0.0)
    assert no_risk[0.0] == 1.0
    assert sum(no_risk.values()) == 1.0


@pytest.mark.parametrize("scale", [-0.1, 100.0])
def test_a_scale_that_leaves_no_probability_is_rejected(scale):
    with pytest.raises(ValueError, match="flood_risk_scale"):
        surge_state_probabilities(scale)


def test_a_repeated_storm_gives_the_same_depths_and_callers_cannot_change_the_cached_ones():
    assets = fleet_frame()
    first = flood_depths(assets, 2.0)
    first["max_depth_m"] = -1.0
    again = flood_depths(assets, 2.0)
    assert np.all(again["max_depth_m"] >= 0.0)
    assert again.set_index("asset_id").loc["LNG-A", "max_depth_m"] > 0.3
