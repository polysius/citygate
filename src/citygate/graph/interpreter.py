"""Running a graph: from an event node, along Exec wires, pulling data as nodes ask for it.

Ported from XCOM123's graph/Interpreter.cpp. A run starts at an event node and follows Exec
wires one node at a time. A node reads an input only when its function asks (``ctx.input``),
and a Pure node behind that input is computed on demand and remembered until the next
Action runs. An Action's outputs hold what it set the last time it ran. Data wires do not
order the run: reading an Action that has not run is an error, so Exec wires must put it first.

citygate adds two things. Variables take their starting values from ``run.variables`` (the
"what if" knobs). And every artifact a node leaves on an output is saved through the run
context together with the artifacts the node read, which is where lineage comes from.
"""

from __future__ import annotations

import random
import sys
from dataclasses import dataclass

from citygate.core.contracts import Artifact
from citygate.core.run import RunContext
from citygate.graph.graph import (
    Connection,
    Graph,
    GraphError,
    InvalidGraphError,
    Node,
    NodePins,
    PinRef,
    has_errors,
    pins_of,
    validate,
)
from citygate.graph.model import NodeDescription, NodeKind, NodeRegistry, PinDescription, Primitive, Value
from citygate.graph.values import coerce, convert, default_value, parse_text, type_of

# How many nodes one event may run before it is stopped as a loop that will not end.
MAX_STEPS = 100_000
# How deep branches and loops may be nested inside one another.
MAX_CALL_DEPTH = 64
# Pure nodes ask for their inputs by calling each other, so a long chain of them goes deep.
MAX_PURE_DEPTH = 200
# Python's default limit of 1000 frames is below what the two limits above can need together.
_RECURSION_LIMIT = 10_000

START_EVENT = "event.start"


class GraphRunError(RuntimeError):
    """A run that failed, and where: the node that raised, or was running when a limit was hit."""

    def __init__(
        self,
        message: str,
        *,
        node_id: int | None = None,
        node_type: str | None = None,
        result: GraphRunResult | None = None,
    ) -> None:
        super().__init__(message)
        self.node_id = node_id
        self.node_type = node_type
        self.result = result


@dataclass
class GraphRunResult:
    status: str  # "ok" or "failed"
    steps: int
    log: list[str]
    error: str = ""
    failed_node_id: int | None = None
    failed_node_type: str | None = None


@dataclass
class _PureResult:
    epoch: int
    values: list[Value]


class _RunStopped(Exception):
    """Raised inside a node when it asks for an input after the run was stopped, so it does not run on defaults."""


class _NodeContext:
    """What one run of one node sees. Satisfies the NodeContext protocol of ``graph.model``."""

    def __init__(self, interpreter: Interpreter, node: Node, pins: NodePins) -> None:
        assert pins.description is not None
        self._interpreter = interpreter
        self._node = node
        self._pins = pins
        self._description = pins.description
        self._inputs: dict[str, Value] = {}
        self.outputs: list[Value] = [default_value(p.type) for p in pins.outputs]
        # Artifacts this node read, which the ones it sets are saved as computed from.
        self.consumed: list[Artifact] = []

    @property
    def run(self) -> RunContext:
        return self._interpreter.run

    def input(self, name: str) -> Value:
        if name in self._inputs:
            return self._inputs[name]
        index = _pin_index(self._pins.inputs, name, self._node)
        if self._pins.inputs[index].type == Primitive.EXEC:
            raise KeyError(f"{name!r} is an Exec pin, which carries no value")
        value = self._interpreter.evaluate_input(self._node, self._pins, index)
        if self._interpreter.stopped:
            raise _RunStopped
        self._inputs[name] = value
        if isinstance(value, Artifact) and all(value.id != a.id for a in self.consumed):
            self.consumed.append(value)
        return value

    def set(self, name: str, value: Value) -> None:
        index = _pin_index(self._pins.outputs, name, self._node)
        pin = self._pins.outputs[index]
        if pin.type == Primitive.EXEC:
            raise KeyError(f"{name!r} is an Exec pin, which carries no value")
        self.outputs[index] = coerce(value, pin.type, f"{self._node.type} output {name!r}")
        if self._description.kind is not NodeKind.PURE:
            # Written through at once, so the body of a loop sees the index the loop just set.
            self._interpreter.outputs[PinRef(self._node.id, index)] = self.outputs[index]

    def execute(self, exec_output: str) -> None:
        index = _pin_index(self._pins.outputs, exec_output, self._node)
        if self._pins.outputs[index].type != Primitive.EXEC:
            raise KeyError(f"{exec_output!r} is not an Exec pin")
        # What follows may read what this node produced so far, so its artifacts are saved first.
        self.save_artifacts()
        self._interpreter.execute(self._node, index)

    def property(self, name: str) -> Value:
        for listed in self._description.properties:
            if listed.name == name:
                held = self._node.properties.get(name)
                return held if held is not None and type_of(held) == listed.type else listed.default
        return self._node.properties.get(name)

    def get_variable(self, name: str) -> Value:
        return self._interpreter.variable(name)

    def set_variable(self, name: str, value: Value) -> None:
        self._interpreter.set_variable(name, value)

    def log(self, line: str) -> None:
        self._interpreter.log.append(line)

    def stopped(self) -> bool:
        return self._interpreter.stopped

    def random(self) -> float:
        """A number in [0, 1) from the run's seeded source: the same on every run with the same seed."""
        return self._interpreter.random.random()

    def save_artifacts(self) -> None:
        """Persist the artifacts on the outputs, as computed from the artifacts this node read.

        Saving twice is a no-op in the run context, so the first call decides the lineage.
        """
        for value in self.outputs:
            if isinstance(value, Artifact):
                self._interpreter.run.save(
                    value, node_id=self._node.id, node_type=self._node.type, consumed=self.consumed
                )


def _pin_index(pins: tuple[PinDescription, ...], name: str, node: Node) -> int:
    for index, pin in enumerate(pins):
        if pin.name == name:
            return index
    raise KeyError(f"{node.type} has no pin named {name!r}")


def _first_exec_output(pins: NodePins) -> int | None:
    return next((i for i, p in enumerate(pins.outputs) if p.type == Primitive.EXEC), None)


class Interpreter:
    def __init__(self, graph: Graph, registry: NodeRegistry, run: RunContext) -> None:
        issues = validate(graph, registry)
        if has_errors(issues):
            raise InvalidGraphError([f"node {i.node_id}: {i.message}" for i in issues if i.is_error])
        self.graph = graph
        self.registry = registry
        self.run = run
        self.variables: dict[str, Value] = self._starting_variables()
        self.outputs: dict[PinRef, Value] = {}  # what each Action's outputs hold from its last run
        self.log: list[str] = []
        self.executed: list[int] = []  # node ids in the order they started
        self.steps = 0
        self.random = random.Random(run.settings.seed)
        self.stopped = False
        self._stop_reason = ""
        self._stop_node: Node | None = None
        self._steps_left = MAX_STEPS
        self._depth = 0
        self._pure_depth = 0
        self._epoch = 0  # advances with every Action, since what Pure nodes worked out may have changed
        self._pure_results: dict[int, _PureResult] = {}
        self._pins: dict[int, NodePins] = {n.id: pins_of(graph, registry, n) for n in graph.nodes}
        self._wire_into: dict[PinRef, Connection] = {c.target: c for c in graph.connections}
        self._wire_from: dict[PinRef, Connection] = {c.source: c for c in graph.connections if self._is_exec(c)}

    # --- Starting a run -----------------------------------------------------------------------

    def _starting_variables(self) -> dict[str, Value]:
        values = {v.name: convert(v.initial, v.type) for v in self.graph.variables}
        unknown = sorted(set(self.run.variables) - set(values))
        if unknown:
            valid = ", ".join(sorted(values)) or "none"
            raise GraphError(f"unknown variable(s) {', '.join(unknown)}; this graph has: {valid}")
        for name, override in self.run.variables.items():
            variable = self.graph.find_variable(name)
            assert variable is not None
            if isinstance(override, str) and variable.type != Primitive.STRING:
                try:
                    override = parse_text(override, variable.type)
                except ValueError as error:
                    raise GraphError(f"variable {name!r}: {error}") from error
            try:
                values[name] = coerce(override, variable.type, f"variable {name!r}")
            except TypeError as error:
                raise GraphError(str(error)) from error
        return values

    def start(self) -> None:
        """Fire every Start event. Raises GraphRunError when a node fails or a limit is hit."""
        previous_limit = sys.getrecursionlimit()
        sys.setrecursionlimit(max(previous_limit, _RECURSION_LIMIT))
        try:
            for node in self.graph.nodes:
                if node.type == START_EVENT:
                    self._run_event(node)
        finally:
            sys.setrecursionlimit(previous_limit)

    def _run_event(self, node: Node) -> None:
        self._steps_left = MAX_STEPS
        self._depth = 0
        next_output = self._run_node(node)
        if next_output is not None:
            self._follow(PinRef(node.id, next_output))
        if self.stopped:
            assert self._stop_node is not None
            raise GraphRunError(
                self._stop_reason, node_id=self._stop_node.id, node_type=self._stop_node.type
            )

    # --- Following Exec wires -----------------------------------------------------------------

    def _is_exec(self, wire: Connection) -> bool:
        source = self.graph.find_node(wire.source.node)
        outputs = self._pins[source.id].outputs if source is not None else ()
        return wire.source.pin < len(outputs) and outputs[wire.source.pin].type == Primitive.EXEC

    def execute(self, node: Node, exec_output: int) -> None:
        """Run what follows an Exec output, and come back when it has finished."""
        if self._depth >= MAX_CALL_DEPTH:
            self._stop(f"Branches and loops are nested more than {MAX_CALL_DEPTH} deep.", node)
            return
        # Every run of the output is a step, even with nothing wired to it, so an empty loop still ends.
        self._count_step(node)
        if self.stopped:
            return
        self._depth += 1
        self._follow(PinRef(node.id, exec_output))
        self._depth -= 1

    def _follow(self, output: PinRef) -> None:
        current = output
        while not self.stopped:
            wire = self._wire_from.get(current)
            if wire is None:
                return
            target = self.graph.find_node(wire.target.node)
            pins = self._pins[wire.target.node]
            if target is None or pins.description is None or pins.description.kind is not NodeKind.ACTION:
                return
            next_output = self._run_node(target)
            if next_output is None:
                return
            current = PinRef(target.id, next_output)

    def _run_node(self, node: Node) -> int | None:
        """Run one Action or Event. Returns the Exec output to follow next, if any."""
        self._count_step(node)
        if self.stopped:
            return None
        pins = self._pins[node.id]
        assert pins.description is not None
        self.executed.append(node.id)
        self._epoch += 1
        context = _NodeContext(self, node, pins)
        self._call(node, pins.description, context)
        if self.stopped:
            return None
        context.save_artifacts()
        for index, pin in enumerate(pins.outputs):
            if pin.type != Primitive.EXEC:
                self.outputs[PinRef(node.id, index)] = context.outputs[index]
        return _first_exec_output(pins) if pins.description.continues_automatically else None

    def _call(self, node: Node, description: NodeDescription, context: _NodeContext) -> None:
        """Run a node's function. Anything it raises becomes a GraphRunError that names the node."""
        try:
            description.run(context)
        except _RunStopped:
            return  # the limit was already recorded; the caller sees `stopped`
        except GraphRunError:
            raise  # already names the innermost node
        except Exception as error:
            raise GraphRunError(
                f"node {node.id} ({node.type}) failed: {error}", node_id=node.id, node_type=node.type
            ) from error

    # --- Pulling data -------------------------------------------------------------------------

    def evaluate_input(self, node: Node, pins: NodePins, index: int) -> Value:
        pin = pins.inputs[index]
        wire = self._wire_into.get(PinRef(node.id, index))
        if wire is not None:
            return convert(self._read_output(wire.source, reader=node), pin.type)
        if index in node.input_values:
            return convert(node.input_values[index], pin.type)
        return convert(pin.default, pin.type)

    def _read_output(self, source: PinRef, reader: Node) -> Value:
        node = self.graph.find_node(source.node)
        assert node is not None
        pins = self._pins[source.node]
        assert pins.description is not None
        if pins.description.kind is NodeKind.PURE:
            return self._evaluate_pure(node, pins)[source.pin]
        if source in self.outputs:
            return self.outputs[source]
        if node.id not in self.executed:
            raise GraphRunError(
                f"node {reader.id} ({reader.type}) reads an output of node {node.id} ({node.type}), which has"
                " not run. A data wire does not order the run: wire Exec so that the source runs first.",
                node_id=reader.id,
                node_type=reader.type,
            )
        # It is running now, or ran and left this pin unset (a loop with nothing to loop over).
        return default_value(pins.outputs[source.pin].type)

    def _evaluate_pure(self, node: Node, pins: NodePins) -> list[Value]:
        cached = self._pure_results.get(node.id)
        if cached is not None and cached.epoch == self._epoch:
            return cached.values
        assert pins.description is not None
        context = _NodeContext(self, node, pins)
        self._count_step(node)
        if self._pure_depth >= MAX_PURE_DEPTH:
            self._stop(f"Nodes that compute a value are chained more than {MAX_PURE_DEPTH} deep.", node)
        if not self.stopped:
            self._pure_depth += 1
            try:
                self._call(node, pins.description, context)
            finally:
                self._pure_depth -= 1
            if not self.stopped:
                context.save_artifacts()
        self._pure_results[node.id] = _PureResult(self._epoch, context.outputs)
        return context.outputs

    # --- Variables, limits --------------------------------------------------------------------

    def variable(self, name: str) -> Value:
        if name not in self.variables:
            raise KeyError(f"there is no variable {name!r}")
        return self.variables[name]

    def set_variable(self, name: str, value: Value) -> None:
        declared = self.graph.find_variable(name)
        if declared is None:
            raise KeyError(f"there is no variable {name!r}")
        self.variables[name] = coerce(value, declared.type, f"variable {name!r}")

    def _count_step(self, node: Node) -> None:
        if self._steps_left <= 0:
            self._stop(f"Stopped after {MAX_STEPS} steps. Is there a loop that never ends?", node)
            return
        self._steps_left -= 1
        self.steps += 1

    def _stop(self, reason: str, node: Node) -> None:
        if not self.stopped:
            self.stopped = True
            self._stop_reason = f"node {node.id} ({node.type}): {reason}"
            self._stop_node = node


def run_graph(graph: Graph, registry: NodeRegistry, run: RunContext) -> GraphRunResult:
    """Run every Start event of ``graph`` inside ``run`` and record how it ended.

    Raises InvalidGraphError or GraphError, before the run starts, for a graph that cannot run or
    a variable override that does not fit. Once started, a failure finishes the run as "failed"
    and raises GraphRunError, whose ``result`` holds the log and the node that failed.
    """
    interpreter = Interpreter(graph, registry, run)
    run.start()
    try:
        interpreter.start()
    except GraphRunError as error:
        result = GraphRunResult(
            status="failed",
            steps=interpreter.steps,
            log=interpreter.log,
            error=str(error),
            failed_node_id=error.node_id,
            failed_node_type=error.node_type,
        )
        error.result = result
        run.finish("failed")
        raise
    except Exception:
        run.finish("failed")  # a bug in the interpreter itself must not leave the run marked as running
        raise
    run.finish("ok")
    return GraphRunResult(status="ok", steps=interpreter.steps, log=interpreter.log)
