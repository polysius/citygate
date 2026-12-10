"""Small turbine fleets for tests, built with the same generator the synthetic world uses."""

from __future__ import annotations

import numpy as np
import pandas as pd

from citygate.assets.synth import SensorModel, simulate_turbine


def run_to_failure_fleet(n_units: int, seed: int = 0, life_range: tuple[int, int] = (60, 100)) -> pd.DataFrame:
    """Turbines that run to failure, with sensors that drift with wear and shift with operating condition."""
    model = SensorModel.draw(np.random.default_rng(0))
    rng = np.random.default_rng(seed)
    frames = []
    for n in range(1, n_units + 1):
        life = int(rng.integers(*life_range))
        frames.append(simulate_turbine(model, rng, life, life, f"U{n:02d}", "history"))
    return pd.concat(frames, ignore_index=True)
