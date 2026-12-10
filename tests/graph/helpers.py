"""A small graph builder and test-only node kinds that pass ScenarioSet artifacts along wires."""

from __future__ import annotations

from datetime import date

import numpy as np

from citygate.core.contracts import ScenarioSet, plan_months
from citygate.core.run import RunContext
from citygate.graph import Graph, GraphRunResult, run_graph
from citygate.graph.model import NodeDescription, NodeKind, NodeRegistry, exec_in, exec_out, pin
from citygate.graph.standard_nodes import register


def scenarios(level: float) -> ScenarioSet:
    """A ScenarioSet whose every monthly demand is ``level``, so tests can tell sets apart by value."""
    return ScenarioSet(
        months=plan_months(date(2025, 11, 1)),
        weather_years=(1990, 1991),
        residential_mmcf=np.full((2, 12), level),
        commercial_mmcf=np.zeros((2, 12)),
    )


def level_of(artifact: ScenarioSet) -> float:
    return float(artifact.residential_mmcf[0, 0])


def build_registry(pure_calls: list[str] | None = None) -> NodeRegistry:
    """The standard nodes plus test nodes. Calls of ``test.counted`` are appended to ``pure_calls``."""
    registry = NodeRegistry()
    register(registry)
    calls = pure_calls if pure_calls is not None else []

    def make(ctx):
        ctx.set("out", scenarios(ctx.input("level")))

    def relay(ctx):
        ctx.set("out", scenarios(level_of(ctx.input("source")) + 1))

    def first_of(ctx):  # reads only "a": "b" is wired but never read, so it is not an input of the result
        ctx.set("out", scenarios(level_of(ctx.input("a")) + 100))

    def merge(ctx):
        ctx.set("out", scenarios(level_of(ctx.input("a")) + level_of(ctx.input("b"))))

    def passthrough(ctx):
        ctx.set("out", ctx.input("source"))

    def sink(ctx):
        ctx.log(f"level {level_of(ctx.input('source')):g}")

    def fail(ctx):
        raise RuntimeError("boom")

    def counted(ctx):
        calls.append("counted")
        ctx.set("result", float(len(calls)))

    def draw(ctx):
        ctx.log(f"{ctx.random():.6f}")

    out = pin("out", "ScenarioSet")
    source = pin("source", "ScenarioSet")
    descriptions = [
        NodeDescription("test.make", "Make", "Test", "", NodeKind.ACTION,
                        (exec_in(), pin("level", "float", 1.0)), (exec_out(), out), make),
        NodeDescription("test.relay", "Relay", "Test", "", NodeKind.ACTION,
                        (exec_in(), source), (exec_out(), out), relay),
        NodeDescription("test.first_of", "First of", "Test", "", NodeKind.ACTION,
                        (exec_in(), pin("a", "ScenarioSet"), pin("b", "ScenarioSet")), (exec_out(), out), first_of),
        NodeDescription("test.merge", "Merge", "Test", "", NodeKind.PURE,
                        (pin("a", "ScenarioSet"), pin("b", "ScenarioSet")), (out,), merge),
        NodeDescription("test.passthrough", "Pass", "Test", "", NodeKind.ACTION,
                        (exec_in(), source), (exec_out(), out), passthrough),
        NodeDescription("test.sink", "Sink", "Test", "", NodeKind.ACTION, (exec_in(), source), (exec_out(),), sink),
        NodeDescription("test.fail", "Fail", "Test", "", NodeKind.ACTION, (exec_in(),), (exec_out(),), fail),
        NodeDescription("test.counted", "Counted", "Test", "", NodeKind.PURE, (), (pin("result", "float"),), counted),
        NodeDescription("test.draw", "Draw", "Test", "", NodeKind.ACTION, (exec_in(),), (exec_out(),), draw),
        NodeDescription("test.wants_forecast", "Wants a Forecast", "Test", "", NodeKind.ACTION,
                        (exec_in(), pin("forecast", "Forecast")), (exec_out(),), lambda ctx: None),
    ]
    for description in descriptions:
        registry.register(description)
    return registry


class Scene:
    """A graph with a Start node, built by pin names."""

    def __init__(self, registry: NodeRegistry) -> None:
        self.registry = registry
        self.graph = Graph()
        self.start = self.graph.add_node("event.start")
        self._tail = self.start

    def add(self, node_type: str, **inputs: object) -> int:
        node_id = self.graph.add_node(node_type)
        for name, value in inputs.items():
            self.graph.set_input(self.registry, node_id, name, value)
        return node_id

    def variable(self, node_type: str, name: str) -> int:
        return self.graph.add_node(node_type, properties={"variable": name})

    def wire(self, from_node: int, from_pin: str, to_node: int, to_pin: str) -> None:
        self.graph.connect(self.registry, from_node, from_pin, to_node, to_pin)

    def then(self, node_type: str, **inputs: object) -> int:
        """Add an action after the last one added with ``then``."""
        node_id = self.add(node_type, **inputs)
        self.wire(self._tail, "then", node_id, "exec")
        self._tail = node_id
        return node_id

    def run(self, run: RunContext) -> GraphRunResult:
        return run_graph(self.graph, self.registry, run)
