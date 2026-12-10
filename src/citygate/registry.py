"""Every kind of node citygate offers, gathered into one registry.

Each module exposes ``register(registry)`` in its ``nodes`` module. Adding a module to
the twin means adding it here and wiring its node into a graph under ``graphs/``.
"""

from __future__ import annotations

import importlib

from citygate.graph.model import NodeRegistry

NODE_MODULES: tuple[str, ...] = (
    "citygate.graph.standard_nodes",
    "citygate.world.nodes",
    "citygate.lakehouse.nodes",
    "citygate.forecast.nodes",
    "citygate.assets.nodes",
    "citygate.hazard.nodes",
    "citygate.vision.nodes",
    "citygate.recsys.nodes",
    "citygate.docs.nodes",
    "citygate.decision.nodes",
    "citygate.report.nodes",
)


def build_registry() -> NodeRegistry:
    registry = NodeRegistry()
    for module in NODE_MODULES:
        importlib.import_module(module).register(registry)
    return registry
