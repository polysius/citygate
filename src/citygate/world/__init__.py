"""The seeded generators that write every synthetic source in ``citygate.core.catalog.SOURCES``.

Each module that owns a synthetic source has a ``synth.generate(settings) -> list[Path]``.
A generator is deterministic for a given seed, so running it again rewrites the same bytes.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path

from citygate.core.settings import Settings

Generator = Callable[[Settings], list[Path]]

# Module name -> "package.module:function". Order matters: later generators read the fleet.
GENERATORS: dict[str, str] = {
    "world": "citygate.world.fleet:generate",
    "assets": "citygate.assets.synth:generate",
    "vision": "citygate.vision.synth:generate",
    "recsys": "citygate.recsys.synth:generate",
    "docs": "citygate.docs.synth:generate",
}


def load_generator(module: str) -> Generator:
    target = GENERATORS[module]
    module_path, function = target.split(":")
    return getattr(importlib.import_module(module_path), function)


def generate_world(settings: Settings, modules: list[str] | None = None) -> dict[str, list[Path]]:
    """Run each generator in order and return the files each one wrote."""
    written: dict[str, list[Path]] = {}
    for module in modules or list(GENERATORS):
        written[module] = load_generator(module)(settings)
    return written
