"""A graph: nodes placed on a canvas, and the wires between their pins.

Ported from XCOM123's graph/Graph.cpp and the validation in graph/Interpreter.cpp. A pin is
named by its node and its place in the list of inputs or outputs of that node's kind (saved
graphs address pins by that index). A wire runs from an output pin to an input pin. Exec wires
say what runs next, and each Exec output has at most one wire. Data wires carry a value, each
input takes at most one, and an output may feed many.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import NamedTuple

from citygate.graph.model import (
    NodeDescription,
    NodeKind,
    NodeRegistry,
    PinDescription,
    PinType,
    Primitive,
    Value,
)
from citygate.graph.values import STORABLE_TYPES, can_convert, convert, default_value, type_of

VARIABLE_PROPERTY = "variable"

Report = Callable[[int, str], None]


class GraphError(ValueError):
    """A graph was used wrongly: an impossible wire, an unknown variable."""


class InvalidGraphError(GraphError):
    """A graph that cannot run, with every problem found."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("invalid graph:\n" + "\n".join(f"  - {p}" for p in problems))


class PinRef(NamedTuple):
    node: int
    pin: int  # index into the inputs or the outputs of the node's kind


class Connection(NamedTuple):
    source: PinRef  # an output pin
    target: PinRef  # an input pin


@dataclass
class Node:
    id: int
    type: str  # the id of its kind in the registry
    x: float = 0.0
    y: float = 0.0
    input_values: dict[int, Value] = field(default_factory=dict)  # typed into inputs that have no wire
    properties: dict[str, Value] = field(default_factory=dict)  # settings that are not pins


@dataclass
class Variable:
    """A named value every node of the graph can read and set."""

    name: str
    type: PinType
    initial: Value


@dataclass(frozen=True)
class NodePins:
    """The pins of a node as its kind says, or none for a kind the registry does not know."""

    description: NodeDescription | None
    inputs: tuple[PinDescription, ...] = ()
    outputs: tuple[PinDescription, ...] = ()


@dataclass(frozen=True)
class Issue:
    node_id: int  # 0 when the issue is about the whole graph
    message: str
    is_error: bool


class Graph:
    def __init__(self) -> None:
        self._nodes: dict[int, Node] = {}
        self.connections: list[Connection] = []
        self.variables: list[Variable] = []
        self.next_id = 1

    # --- Nodes and variables ------------------------------------------------------------------

    @property
    def nodes(self) -> list[Node]:
        return list(self._nodes.values())

    def find_node(self, node_id: int) -> Node | None:
        return self._nodes.get(node_id)

    def add_node(
        self,
        node_type: str,
        x: float = 0.0,
        y: float = 0.0,
        *,
        properties: dict[str, Value] | None = None,
    ) -> int:
        """Add a node and return its id, which stays the same for the life of the node.

        The kind need not be registered yet; ``validate`` says when it is not.
        """
        node = Node(self.next_id, node_type, x, y, properties=dict(properties or {}))
        self.next_id += 1
        self._nodes[node.id] = node
        return node.id

    def add_loaded_node(self, node: Node) -> None:
        self._nodes[node.id] = node
        self.next_id = max(self.next_id, node.id + 1)

    def remove_node(self, node_id: int) -> None:
        self._nodes.pop(node_id)
        self.connections = [c for c in self.connections if node_id not in (c.source.node, c.target.node)]

    def set_input(self, registry: NodeRegistry, node_id: int, pin: str, value: Value) -> None:
        """Type a value into an input that has no wire."""
        ref = self._pin_ref(registry, node_id, pin, output=False)
        self._nodes[node_id].input_values[ref.pin] = value

    def set_property(self, node_id: int, name: str, value: Value) -> None:
        self._nodes[node_id].properties[name] = value

    def find_variable(self, name: str) -> Variable | None:
        return next((v for v in self.variables if v.name == name), None)

    def add_variable(self, name: str, pin_type: PinType, initial: Value = None) -> None:
        if pin_type not in STORABLE_TYPES:
            raise GraphError(f"variable {name!r} cannot have type {pin_type!r}; use one of {list(STORABLE_TYPES)}")
        if self.find_variable(name) is not None:
            raise GraphError(f"variable {name!r} is already declared")
        self.variables.append(Variable(name, pin_type, convert(initial, pin_type)))

    # --- Wires --------------------------------------------------------------------------------

    def connection_into(self, target: PinRef) -> Connection | None:
        return next((c for c in self.connections if c.target == target), None)

    def connections_from(self, source: PinRef) -> list[Connection]:
        return [c for c in self.connections if c.source == source]

    def disconnect_input(self, target: PinRef) -> None:
        self.connections = [c for c in self.connections if c.target != target]

    def disconnect_output(self, source: PinRef) -> None:
        self.connections = [c for c in self.connections if c.source != source]

    def why_not_connect(
        self, registry: NodeRegistry, from_node: int, from_pin: int | str, to_node: int, to_pin: int | str
    ) -> str:
        """Why a wire between these pins cannot be made, or an empty string if it can."""
        try:
            source = self._pin_ref(registry, from_node, from_pin, output=True)
            target = self._pin_ref(registry, to_node, to_pin, output=False)
        except GraphError as error:
            return str(error)
        return self.why_not_wire(registry, source, target)

    def connect(
        self, registry: NodeRegistry, from_node: int, from_pin: int | str, to_node: int, to_pin: int | str
    ) -> None:
        """Draw a wire, replacing the wire already in the input and the one already out of an Exec output.

        Raises GraphError, saying why, when the pins are missing, the types do not fit (see
        ``can_convert``), or the wire would close a loop. The graph is then unchanged.
        """
        source = self._pin_ref(registry, from_node, from_pin, output=True)
        target = self._pin_ref(registry, to_node, to_pin, output=False)
        why = self.why_not_wire(registry, source, target)
        if why:
            raise GraphError(why)
        self.disconnect_input(target)
        if pins_of(self, registry, self._nodes[source.node]).outputs[source.pin].type == Primitive.EXEC:
            self.disconnect_output(source)  # an Exec pin leads to one place only
        self.connections.append(Connection(source, target))

    def why_not_wire(self, registry: NodeRegistry, source: PinRef, target: PinRef) -> str:
        from_node = self.find_node(source.node)
        to_node = self.find_node(target.node)
        if from_node is None or to_node is None:
            return "One of the nodes is not there."
        if source.node == target.node:
            return "A node cannot be wired to itself."
        from_pins = pins_of(self, registry, from_node)
        to_pins = pins_of(self, registry, to_node)
        if from_pins.description is None or to_pins.description is None:
            return "A node of an unknown kind has no pins."
        if not 0 <= source.pin < len(from_pins.outputs):
            return "The wire has to start at an output pin."
        if not 0 <= target.pin < len(to_pins.inputs):
            return "The wire has to end at an input pin."
        from_type = from_pins.outputs[source.pin].type
        to_type = to_pins.inputs[target.pin].type
        if (from_type == Primitive.EXEC) != (to_type == Primitive.EXEC):
            return "Execution pins only join other execution pins."
        if not can_convert(from_type, to_type):
            return f"A {from_type} cannot be turned into a {to_type}."
        if self._would_close_loop(registry, source, target, exec_wire=from_type == Primitive.EXEC):
            return "That wire would make a loop."
        return ""

    def _would_close_loop(self, registry: NodeRegistry, source: PinRef, target: PinRef, *, exec_wire: bool) -> bool:
        """Whether ``target.node`` already leads back to ``source.node`` along wires of the same sort.

        Exec wires may not loop (a loop is what the For node is for). Data wires may not loop between
        Pure nodes, which would ask for their own result without end; an action's outputs are stored
        and read, so a data wire around an action is fine.
        """
        onward: dict[int, list[int]] = {}
        for wire in self.connections:
            if self._is_walkable(registry, wire, exec_wire):
                onward.setdefault(wire.source.node, []).append(wire.target.node)
        stack = [target.node]
        seen: set[int] = set()
        while stack:
            current = stack.pop()
            if current == source.node:
                return True
            if current not in seen:
                seen.add(current)
                stack.extend(onward.get(current, ()))
        return False

    def _is_walkable(self, registry: NodeRegistry, wire: Connection, exec_wire: bool) -> bool:
        from_node = self.find_node(wire.source.node)
        to_node = self.find_node(wire.target.node)
        if from_node is None or to_node is None:
            return False
        from_pins = pins_of(self, registry, from_node)
        if not 0 <= wire.source.pin < len(from_pins.outputs):
            return False
        if (from_pins.outputs[wire.source.pin].type == Primitive.EXEC) != exec_wire:
            return False
        if exec_wire:
            return True
        to_pins = pins_of(self, registry, to_node)
        return (
            from_pins.description is not None
            and to_pins.description is not None
            and from_pins.description.kind is NodeKind.PURE
            and to_pins.description.kind is NodeKind.PURE
        )

    def _pin_ref(self, registry: NodeRegistry, node_id: int, pin: int | str, *, output: bool) -> PinRef:
        """The pin of a node by name or index. Raises GraphError for a pin that is not there."""
        node = self.find_node(node_id)
        if node is None:
            raise GraphError(f"node {node_id} is not there")
        if isinstance(pin, int):
            return PinRef(node_id, pin)
        pins = pins_of(self, registry, node)
        listed = pins.outputs if output else pins.inputs
        for index, candidate in enumerate(listed):
            if candidate.name == pin:
                return PinRef(node_id, index)
        direction = "output" if output else "input"
        raise GraphError(f"node {node_id} ({node.type}) has no {direction} pin named {pin!r}")


def pins_of(graph: Graph, registry: NodeRegistry, node: Node) -> NodePins:
    """The pins of a node. For a variable node every non-Exec pin has the type of the variable."""
    description = registry.find(node.type)
    if description is None:
        return NodePins(None)
    if not description.uses_variable:
        return NodePins(description, description.inputs, description.outputs)
    named = node.properties.get(VARIABLE_PROPERTY)
    variable = graph.find_variable(named) if isinstance(named, str) else None
    value_type = variable.type if variable is not None else Primitive.FLOAT

    def retyped(pin: PinDescription) -> PinDescription:
        if pin.type == Primitive.EXEC:
            return pin
        return replace(pin, type=value_type, default=default_value(value_type))

    return NodePins(
        description,
        tuple(retyped(p) for p in description.inputs),
        tuple(retyped(p) for p in description.outputs),
    )


def validate(graph: Graph, registry: NodeRegistry) -> list[Issue]:
    """Everything wrong with a graph, errors first found per node and then warnings about the whole."""
    issues: list[Issue] = []

    def error(node_id: int, message: str) -> None:
        issues.append(Issue(node_id, message, True))

    def warning(node_id: int, message: str) -> None:
        issues.append(Issue(node_id, message, False))

    for node in graph.nodes:
        pins = pins_of(graph, registry, node)
        if pins.description is None:
            error(node.id, f"The kind of node {node.type!r} is not known.")
            continue
        _check_variable_node(graph, node, pins.description, error)
        _check_properties(node, pins.description, warning)
        for index in node.input_values:
            if not 0 <= index < len(pins.inputs):
                warning(node.id, f"A value was typed into input {index}, which this kind of node does not have.")

    _check_wires(graph, registry, error)
    issues.extend(_reachability_warnings(graph, registry))
    return issues


def has_errors(issues: list[Issue]) -> bool:
    return any(issue.is_error for issue in issues)


def _check_variable_node(graph: Graph, node: Node, description: NodeDescription, error: Report) -> None:
    if not description.uses_variable:
        return
    named = node.properties.get(VARIABLE_PROPERTY)
    if not isinstance(named, str) or graph.find_variable(named) is None:
        error(node.id, "Choose a variable that exists.")


def _check_properties(node: Node, description: NodeDescription, warning: Report) -> None:
    for prop in description.properties:
        if prop.name not in node.properties:
            continue
        held = node.properties[prop.name]
        if type_of(held) != prop.type:
            warning(node.id, f"The setting {prop.name!r} is not a {prop.type}, so the default is used.")
        elif prop.choices and held not in prop.choices:
            warning(node.id, f"{held!r} is not one of the choices for {prop.name!r}.")


def _check_wires(graph: Graph, registry: NodeRegistry, error: Report) -> None:
    for wire in graph.connections:
        why = graph.why_not_wire(registry, wire.source, wire.target)
        if why:
            error(wire.target.node, f"A wire does not work: {why}")
    # The editor never draws two wires into one input, or two out of one Exec output: they come from a damaged file.
    into: dict[PinRef, int] = {}
    out_of: dict[PinRef, int] = {}
    for wire in graph.connections:
        into[wire.target] = into.get(wire.target, 0) + 1
        out_of[wire.source] = out_of.get(wire.source, 0) + 1
    for target, count in into.items():
        if count > 1:
            error(target.node, "More than one wire goes into the same input.")
    for source, count in out_of.items():
        node = graph.find_node(source.node)
        if count < 2 or node is None:
            continue
        outputs = pins_of(graph, registry, node).outputs
        if source.pin < len(outputs) and outputs[source.pin].type == Primitive.EXEC:
            error(source.node, "An execution output leads to more than one node.")


def _reachability_warnings(graph: Graph, registry: NodeRegistry) -> list[Issue]:
    kinds = {n.id: pins_of(graph, registry, n).description for n in graph.nodes}
    events = [n for n, d in kinds.items() if d is not None and d.kind is NodeKind.EVENT]
    issues: list[Issue] = []
    if not events and graph.nodes:
        issues.append(Issue(0, "Nothing starts this graph. Add a 'Start' event.", False))
    reached: set[int] = set()
    frontier = list(events)
    while frontier:
        current = frontier.pop()
        if current in reached:
            continue
        reached.add(current)
        node = graph.find_node(current)
        if node is None:  # a wire into a node that is not there; _check_wires reports it
            continue
        outputs = pins_of(graph, registry, node).outputs
        for index, output in enumerate(outputs):
            if output.type == Primitive.EXEC:
                frontier.extend(c.target.node for c in graph.connections_from(PinRef(current, index)))
    for node_id, description in kinds.items():
        if description is not None and description.kind is NodeKind.ACTION and node_id not in reached:
            issues.append(Issue(node_id, "This node never runs: no event leads to it.", False))
    return issues
