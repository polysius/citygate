"""Time a step that a test holds to a budget.

A budget that guards against a slowdown reads ``cpu_seconds``: the processor time of this whole
process, all threads, which other programs on a busy machine barely move. Child processes and
time spent waiting are not in it. A budget on a deadline the product enforces itself reads
``wall_seconds``, because that deadline is in wall time.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass


@dataclass
class Timing:
    """Filled in when the ``stopwatch`` block ends."""

    cpu_seconds: float = 0.0
    wall_seconds: float = 0.0


@contextmanager
def stopwatch() -> Iterator[Timing]:
    timing = Timing()
    cpu_started, wall_started = time.process_time(), time.perf_counter()
    yield timing
    timing.cpu_seconds = time.process_time() - cpu_started
    timing.wall_seconds = time.perf_counter() - wall_started
