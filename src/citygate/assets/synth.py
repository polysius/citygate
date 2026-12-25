"""Seeded turbine telemetry in the C-MAPSS layout, with degradation physics.

Ported from sensor-edge-ai's test fleet (``tests/synthetic.py::make_fleet``): run-to-failure
turbines whose sensors drift with age and shift with operating condition, plus constant
sensors. Extended with what makes C-MAPSS hard: exponential wear, a per-turbine wear rate and
baseline, a shared load factor that correlates the sensor noise, and six operating conditions
that change from cycle to cycle.

Two fleets are written to ``sensor_readings``:
- ``history``: about a hundred turbines run to failure, for training and held-out evaluation.
- ``current``: one turbine per compressor unit id, each cut off at a seeded point so its true
  remaining life spans roughly 10 to 250 cycles (40 to 1000 days, see data.py), so some fail inside
  the plan year and most after it. At least one is due inside its first quarter and one carries an
  injected sensor drift.
``sensor_truth`` holds the true remaining life of the current units, for scoring only.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from citygate.assets.data import (
    DAYS_PER_CYCLE,
    N_OPERATING_CONDITIONS,
    SENSOR_COLUMNS,
    SETTING_COLUMNS,
)
from citygate.core.catalog import SOURCES_BY_NAME
from citygate.core.settings import Settings
from citygate.world.fleet import compressor_unit_ids

N_HISTORY_UNITS = 100
HISTORY_LIFE_MEAN, HISTORY_LIFE_SD = 230.0, 45.0
MIN_LIFE, MAX_LIFE = 140, 360
# Current units are observed for at least this many cycles, so every one has a window of history.
MIN_OBSERVED_CYCLES = 45
CURRENT_RUL_RANGE = (10, 250)
# The most cycles a unit can have left and still fail in the first quarter of the plan year.
FIRST_QUARTER_CYCLES = 90 // DAYS_PER_CYCLE

# Wear is exp(-remaining_life / timescale): 1 at failure, 0.37 one timescale before it, as in C-MAPSS where
# every engine ends at a similar degraded state whatever its lifetime.
WEAR_TIMESCALE_CYCLES = 45.0
# How far a wearing sensor moves by failure, and how far a new turbine's baseline sits from the fleet's, in noise sds.
WEAR_GAIN_SIGMAS = (8.0, 16.0)
BASELINE_SD_SIGMAS = 0.4

# Sensors whose raw value never changes within an operating condition.
CONSTANT_CHANNELS = (0, 4, 5, 9, 15, 17)
# Sensors that respond to wear. The others only follow the operating condition and the load.
WEARING_CHANNELS = (1, 2, 3, 6, 7, 10, 11, 12, 13, 14, 19)

# The injected fault is a failing sensor board: these non-wearing channels drift away together over the
# last cycles, in units of their noise. One channel alone is nearly invisible to an isolation forest
# (see the injected-fault check in the tests), so the fault touches several.
FAULT_CHANNELS = (8, 16, 18, 20)
FAULT_DRIFT_SIGMAS = 12.0
FAULT_CYCLES = 30
# The faulty turbine is healthy otherwise, so its alert cannot be mistaken for end-of-life wear.
FAULT_MIN_RUL = 100

OPERATING_CONDITIONS = np.array([
    [0.0, 0.0, 100.0],
    [10.0, 0.25, 100.0],
    [20.0, 0.70, 100.0],
    [25.0, 0.62, 60.0],
    [35.0, 0.84, 100.0],
    [42.0, 0.84, 40.0],
])
assert len(OPERATING_CONDITIONS) == N_OPERATING_CONDITIONS


@dataclass(frozen=True)
class SensorModel:
    """How each of the 21 channels reads: shared by every turbine of the fleet."""

    base: np.ndarray  # (21,)
    condition_shift: np.ndarray  # (conditions, 21)
    noise_sd: np.ndarray  # (21,)
    wear_gain: np.ndarray  # (21,) signed, in raw units at failure; 0 for non-wearing channels
    load_loading: np.ndarray  # (21,)

    @classmethod
    def draw(cls, rng: np.random.Generator) -> SensorModel:
        n = len(SENSOR_COLUMNS)
        noise_sd = rng.uniform(0.5, 1.5, n)
        wear_gain = np.zeros(n)
        wearing = list(WEARING_CHANNELS)
        direction = rng.choice([-1.0, 1.0], len(wearing))
        wear_gain[wearing] = direction * rng.uniform(*WEAR_GAIN_SIGMAS, len(wearing)) * noise_sd[wearing]
        load_loading = rng.uniform(-0.8, 0.8, n) * noise_sd
        for constant in CONSTANT_CHANNELS:
            noise_sd[constant] = 0.0
            load_loading[constant] = 0.0
        return cls(
            base=rng.uniform(50.0, 700.0, n),
            condition_shift=rng.normal(0.0, 25.0, (N_OPERATING_CONDITIONS, n)),
            noise_sd=noise_sd,
            wear_gain=wear_gain,
            load_loading=load_loading,
        )


def _wear(remaining_life: np.ndarray, timescale: float) -> np.ndarray:
    return np.exp(-remaining_life / timescale)


def simulate_turbine(
    model: SensorModel, rng: np.random.Generator, life: int, n_observed: int, unit_id: str, fleet: str
) -> pd.DataFrame:
    """The first ``n_observed`` cycles of a turbine that fails at cycle ``life``."""
    n_sensors = len(SENSOR_COLUMNS)
    cycles = np.arange(1, n_observed + 1)
    condition = rng.integers(0, N_OPERATING_CONDITIONS, size=n_observed)

    timescale = WEAR_TIMESCALE_CYCLES * rng.lognormal(0.0, 0.15)  # each turbine wears at its own pace
    baseline = rng.normal(0.0, BASELINE_SD_SIGMAS, n_sensors) * model.noise_sd
    load = _ar1(rng, n_observed)  # a shared factor that moves many sensors together
    noise = rng.normal(0.0, 1.0, (n_observed, n_sensors)) * model.noise_sd

    readings = (
        model.base
        + model.condition_shift[condition]
        + baseline
        + load[:, None] * model.load_loading
        + _wear(life - cycles, timescale)[:, None] * model.wear_gain
        + noise
    )
    settings = OPERATING_CONDITIONS[condition] + rng.normal(0.0, 0.001, (n_observed, len(SETTING_COLUMNS)))

    frame = pd.DataFrame(readings, columns=SENSOR_COLUMNS)
    frame.insert(0, "cycle", cycles)
    frame.insert(0, "unit_id", unit_id)
    frame.insert(0, "fleet", fleet)
    for i, name in enumerate(SETTING_COLUMNS):
        frame.insert(3 + i, name, settings[:, i])
    return frame


def _ar1(rng: np.random.Generator, n: int, persistence: float = 0.9) -> np.ndarray:
    shocks = rng.normal(0.0, np.sqrt(1 - persistence**2), n)
    values = np.empty(n)
    values[0] = rng.normal()
    for t in range(1, n):
        values[t] = persistence * values[t - 1] + shocks[t]
    return values


def inject_sensor_drift(frame: pd.DataFrame, model: SensorModel) -> pd.DataFrame:
    """Drift the ``FAULT_CHANNELS`` over the last cycles of a turbine's telemetry, in raw units."""
    drifted = frame.copy()
    n_ramp = min(FAULT_CYCLES, len(frame))
    last_rows = drifted.index[-n_ramp:]
    for channel in FAULT_CHANNELS:
        ramp = np.linspace(0.0, FAULT_DRIFT_SIGMAS * model.noise_sd[channel], n_ramp)
        drifted.loc[last_rows, SENSOR_COLUMNS[channel]] += ramp
    return drifted


@dataclass(frozen=True)
class CurrentUnit:
    unit_id: str
    true_rul_cycles: int
    life: int
    has_fault: bool

    @property
    def n_observed(self) -> int:
        return self.life - self.true_rul_cycles


def plan_current_fleet(seed: int, unit_ids: list[str]) -> list[CurrentUnit]:
    """Where each current unit is cut off, and which one carries the sensor fault.

    True remaining lives are spread evenly over ``CURRENT_RUL_RANGE`` with jitter, so the fleet
    always holds units due soon and units far from due. The shortest is kept within
    ``FIRST_QUARTER_CYCLES``, so at least one unit fails inside the first quarter of the plan year.
    """
    rng = np.random.default_rng([seed, 1])
    low, high = CURRENT_RUL_RANGE
    n = len(unit_ids)
    spacing = (high - low) / (n - 1)
    ruls = np.linspace(low, high, n) + rng.uniform(-spacing / 3, spacing / 3, n)
    ruls = np.clip(np.round(ruls), low, high).astype(int)
    ruls[0] = int(rng.integers(low, FIRST_QUARTER_CYCLES + 1))
    ruls = rng.permutation(ruls)

    faulty = int(rng.choice(np.flatnonzero(ruls >= FAULT_MIN_RUL)))
    units = []
    for i, (unit_id, rul) in enumerate(zip(unit_ids, ruls, strict=True)):
        life_draw = int(np.clip(rng.normal(HISTORY_LIFE_MEAN, HISTORY_LIFE_SD), MIN_LIFE, MAX_LIFE))
        n_observed = max(life_draw - int(rul), MIN_OBSERVED_CYCLES)
        units.append(CurrentUnit(unit_id, int(rul), n_observed + int(rul), has_fault=i == faulty))
    return units


def build_fleets(seed: int, unit_ids: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The ``sensor_readings`` and ``sensor_truth`` frames for one seed."""
    model = SensorModel.draw(np.random.default_rng([seed, 0]))

    history_rng = np.random.default_rng([seed, 2])
    frames = []
    for n in range(1, N_HISTORY_UNITS + 1):
        life = int(np.clip(history_rng.normal(HISTORY_LIFE_MEAN, HISTORY_LIFE_SD), MIN_LIFE, MAX_LIFE))
        frames.append(simulate_turbine(model, history_rng, life, life, f"H{n:03d}", "history"))

    current_rng = np.random.default_rng([seed, 3])
    current_units = plan_current_fleet(seed, unit_ids)
    for unit in current_units:
        frame = simulate_turbine(model, current_rng, unit.life, unit.n_observed, unit.unit_id, "current")
        if unit.has_fault:
            frame = inject_sensor_drift(frame, model)
        frames.append(frame)

    readings = pd.concat(frames, ignore_index=True)
    readings[[*SETTING_COLUMNS, *SENSOR_COLUMNS]] = readings[[*SETTING_COLUMNS, *SENSOR_COLUMNS]].round(4)
    truth = pd.DataFrame(
        [(u.unit_id, u.true_rul_cycles) for u in current_units],
        columns=list(SOURCES_BY_NAME["sensor_truth"].columns),
    )
    return readings, truth


def generate(settings: Settings) -> list[Path]:
    """Write ``sensor_readings`` and ``sensor_truth`` under the data directory."""
    readings, truth = build_fleets(settings.seed, compressor_unit_ids())
    written = []
    for name, frame in (("sensor_readings", readings), ("sensor_truth", truth)):
        source = SOURCES_BY_NAME[name]
        frame = frame[list(source.columns)]
        path = settings.data_dir / source.path
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        written.append(path)
    return written
