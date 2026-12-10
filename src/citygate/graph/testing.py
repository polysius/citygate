"""Run one node's function outside a graph, for module tests of node adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from citygate.core.contracts import Artifact
from citygate.core.run import RunContext
from citygate.graph.model import NodeDescription, Primitive, Value


@dataclass
class FakeContext:
    """A NodeContext with inputs given up front. Artifacts set on outputs are saved like a real run."""

    description: NodeDescription
    run: RunContext
    inputs: Mapping[str, Value] = field(default_factory=dict)
    properties: Mapping[str, Value] = field(default_factory=dict)
    variables: dict[str, Value] = field(default_factory=dict)
    outputs: dict[str, Value] = field(default_factory=dict)
    executed: list[str] = field(default_factory=list)
    lines: list[str] = field(default_factory=list)

    def input(self, name: str) -> Value:
        pin_ = self.description.inputs[self.description.input_index(name)]
        return self.inputs.get(name, pin_.default)

    def set(self, name: str, value: Value) -> None:
        self.description.output_index(name)  # raises StopIteration for an unknown pin
        self.outputs[name] = value

    def execute(self, exec_output: str) -> None:
        self.executed.append(exec_output)

    def property(self, name: str) -> Value:
        return self.properties.get(name)

    def get_variable(self, name: str) -> Value:
        return self.variables.get(name)

    def set_variable(self, name: str, value: Value) -> None:
        self.variables[name] = value

    def log(self, line: str) -> None:
        self.lines.append(line)

    def stopped(self) -> bool:
        return False


def run_node(
    description: NodeDescription,
    run: RunContext,
    inputs: Mapping[str, Value] | None = None,
    properties: Mapping[str, Value] | None = None,
) -> dict[str, Value]:
    """Run ``description`` once with ``inputs`` and return its outputs, saving any artifacts it sets."""
    ctx = FakeContext(description, run, dict(inputs or {}), dict(properties or {}))
    description.run(ctx)
    consumed = [v for v in ctx.inputs.values() if isinstance(v, Artifact)]
    for name, value in ctx.outputs.items():
        pin_ = description.outputs[description.output_index(name)]
        if isinstance(value, Artifact) and pin_.type != Primitive.EXEC:
            run.save(value, node_id=0, node_type=description.id, consumed=consumed)
    return dict(ctx.outputs)
