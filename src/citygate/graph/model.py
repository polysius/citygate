"""What a kind of node is: its pins, how it takes part in a run, and the function it runs.

Ported from XCOM123's visual scripting (src/graph/NodeRegistry.h). The semantics are the
same: an Event node starts a run, Action nodes run in turn along Exec wires, and Pure
nodes compute on demand when something reads their outputs. Two things changed for a
data platform. Pins are addressed by name in Python (saved graphs still use indices,
as XCOM123's JSON does), and besides the primitive types a pin can carry an artifact,
named by its kind ("Forecast", "SupplyPlan", ...), so data flows along the wires.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Protocol

from citygate.core.contracts import ARTIFACT_KINDS, Artifact

if TYPE_CHECKING:
    from citygate.core.run import RunContext


class Primitive(StrEnum):
    EXEC = "exec"
    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    STRING = "string"


# A pin type is a primitive name or an artifact kind such as "Forecast".
PinType = str

Value = bool | int | float | str | Artifact | None


def is_valid_pin_type(pin_type: PinType) -> bool:
    return pin_type in Primitive._value2member_map_ or pin_type in ARTIFACT_KINDS


def is_artifact_type(pin_type: PinType) -> bool:
    return pin_type in ARTIFACT_KINDS


class NodeKind(StrEnum):
    EVENT = "event"  # starts a run: no way in, and an Exec out
    ACTION = "action"  # runs when the Exec wire before it reaches it, then passes on
    PURE = "pure"  # no Exec pins; computes whenever something needs its result


@dataclass(frozen=True)
class PinDescription:
    name: str
    type: PinType
    default: Value = None  # what an unwired input holds; ignored for Exec and outputs
    tooltip: str = ""

    def __post_init__(self) -> None:
        if not is_valid_pin_type(self.type):
            raise ValueError(f"pin {self.name!r} has unknown type {self.type!r}")


@dataclass(frozen=True)
class PropertyDescription:
    """A setting of a node that is not a pin, chosen once, such as which variable it reads."""

    name: str
    type: PinType
    default: Value = None
    tooltip: str = ""
    choices: tuple[str, ...] = ()


class NodeContext(Protocol):
    """What a node's function can see and do while it runs."""

    @property
    def run(self) -> RunContext: ...

    def input(self, name: str) -> Value:
        """The value on an input pin, already converted to the pin's type."""
        ...

    def set(self, name: str, value: Value) -> None:
        """Leave a result on an output pin."""
        ...

    def execute(self, exec_output: str) -> None:
        """Run everything wired after this Exec output, and come back when it has finished."""
        ...

    def property(self, name: str) -> Value: ...

    def get_variable(self, name: str) -> Value: ...

    def set_variable(self, name: str, value: Value) -> None: ...

    def log(self, line: str) -> None: ...

    def stopped(self) -> bool:
        """Whether the run has been stopped (too many steps, too deep), so a loop can give up."""
        ...


NodeFunction = Callable[[NodeContext], None]


@dataclass(frozen=True)
class NodeDescription:
    id: str  # "forecast.train"; also what a saved graph calls the kind
    title: str
    category: str
    tooltip: str
    kind: NodeKind
    inputs: tuple[PinDescription, ...]
    outputs: tuple[PinDescription, ...]
    run: NodeFunction
    # A node that picks which Exec output goes on (a branch, a loop) calls ctx.execute itself and
    # sets this to False. Every other action goes on to its first Exec output when it is done.
    continues_automatically: bool = True
    uses_variable: bool = False
    properties: tuple[PropertyDescription, ...] = ()

    def __post_init__(self) -> None:
        for pins, direction in ((self.inputs, "input"), (self.outputs, "output")):
            names = [p.name for p in pins]
            if len(names) != len(set(names)):
                raise ValueError(f"{self.id} has duplicate {direction} pin names")
        has_exec_in = any(p.type == Primitive.EXEC for p in self.inputs)
        has_exec_out = any(p.type == Primitive.EXEC for p in self.outputs)
        if self.kind is NodeKind.PURE and (has_exec_in or has_exec_out):
            raise ValueError(f"pure node {self.id} cannot have Exec pins")
        if self.kind is NodeKind.EVENT and (has_exec_in or not has_exec_out):
            raise ValueError(f"event node {self.id} needs an Exec output and no Exec input")
        if self.kind is NodeKind.ACTION and not has_exec_in:
            raise ValueError(f"action node {self.id} needs an Exec input")

    def input_index(self, name: str) -> int:
        return next(i for i, p in enumerate(self.inputs) if p.name == name)

    def output_index(self, name: str) -> int:
        return next(i for i, p in enumerate(self.outputs) if p.name == name)


@dataclass
class NodeRegistry:
    _kinds: dict[str, NodeDescription] = field(default_factory=dict)

    def register(self, description: NodeDescription) -> None:
        """Add a kind of node. A second kind with the same id replaces the first."""
        self._kinds[description.id] = description

    def find(self, node_type: str) -> NodeDescription | None:
        return self._kinds.get(node_type)

    def all(self) -> list[NodeDescription]:
        return [self._kinds[k] for k in sorted(self._kinds)]

    def __iter__(self) -> Iterator[NodeDescription]:
        return iter(self.all())

    def __len__(self) -> int:
        return len(self._kinds)


# Shorthands for node adapters, which declare many pins.
def exec_in(name: str = "exec") -> PinDescription:
    return PinDescription(name, Primitive.EXEC)


def exec_out(name: str = "then") -> PinDescription:
    return PinDescription(name, Primitive.EXEC)


def pin(name: str, pin_type: PinType, default: Value = None, tooltip: str = "") -> PinDescription:
    return PinDescription(name, pin_type, default, tooltip)
