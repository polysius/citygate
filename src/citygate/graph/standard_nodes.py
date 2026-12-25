"""The nodes every graph can use: events, flow, math, comparison, logic, variables and text.

Ported from XCOM123's graph/StandardNodes.cpp, keeping the small subset a data graph needs.
Ticks, timers, keys, vectors and every game node were left out. Module nodes (forecasting,
supply planning, ...) are registered by their own packages.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from citygate.graph.graph import VARIABLE_PROPERTY
from citygate.graph.model import (
    NodeContext,
    NodeDescription,
    NodeFunction,
    NodeKind,
    NodeRegistry,
    PinDescription,
    PropertyDescription,
    exec_in,
    exec_out,
    pin,
)


def _pure(
    node_id: str,
    title: str,
    category: str,
    tooltip: str,
    inputs: tuple[PinDescription, ...],
    outputs: tuple[PinDescription, ...],
    run: NodeFunction,
) -> NodeDescription:
    return NodeDescription(node_id, title, category, tooltip, NodeKind.PURE, inputs, outputs, run)


def _action(
    node_id: str,
    title: str,
    category: str,
    tooltip: str,
    inputs: tuple[PinDescription, ...],
    outputs: tuple[PinDescription, ...],
    run: NodeFunction,
    *,
    continues_automatically: bool = True,
) -> NodeDescription:
    """An action starts with an Exec input and, unless it says otherwise, goes on from its first Exec output."""
    return NodeDescription(
        node_id, title, category, tooltip, NodeKind.ACTION, (exec_in(), *inputs), outputs, run,
        continues_automatically=continues_automatically,
    )


# --- Events and flow ---------------------------------------------------------------------------


class RunFailed(Exception):
    """Raised by ``flow.fail``: the graph itself decided that this run did not succeed."""


def _noop(ctx: NodeContext) -> None:
    return None


def _branch(ctx: NodeContext) -> None:
    ctx.execute("true" if ctx.input("condition") else "false")


def _fail(ctx: NodeContext) -> None:
    raise RunFailed(str(ctx.input("message")))


def _sequence(ctx: NodeContext) -> None:
    for output in ("then_0", "then_1", "then_2"):
        ctx.execute(output)


def _for_loop(ctx: NodeContext) -> None:
    first, last = ctx.input("first"), ctx.input("last")
    for index in range(first, last + 1):  # type: ignore[operator]
        if ctx.stopped():
            break
        ctx.set("index", index)
        ctx.execute("loop_body")
    ctx.execute("completed")


def _flow_nodes() -> list[NodeDescription]:
    return [
        NodeDescription(
            "event.start", "Start", "Events", "Runs once, when the graph starts.",
            NodeKind.EVENT, (), (exec_out(),), _noop,
        ),
        _action(
            "flow.branch", "Branch", "Flow", "Goes on from True or from False, depending on the condition.",
            (pin("condition", "bool"),), (exec_out("true"), exec_out("false")), _branch,
            continues_automatically=False,
        ),
        _action(
            "flow.fail", "Fail run", "Flow", "Ends the run as failed, with the message saying why.",
            (pin("message", "string", "The run failed."),), (), _fail,
        ),
        _action(
            "flow.sequence", "Sequence", "Flow", "Runs what follows each output, one after the other, from the first.",
            (), (exec_out("then_0"), exec_out("then_1"), exec_out("then_2")), _sequence,
            continues_automatically=False,
        ),
        _action(
            "flow.for_loop", "For loop", "Flow",
            "Runs the loop body once for every whole number from First to Last, then goes on from Completed.",
            (pin("first", "int", 0), pin("last", "int", 9)),
            (exec_out("loop_body"), pin("index", "int"), exec_out("completed")),
            _for_loop,
            continues_automatically=False,
        ),
    ]


# --- Math, comparison, logic -------------------------------------------------------------------


def _divide(a: float, b: float) -> float:
    return 0.0 if b == 0 else a / b


_ARITHMETIC: dict[str, tuple[str, str, Callable[[float, float], float]]] = {
    "math.add": ("Add", "A plus B.", lambda a, b: a + b),
    "math.subtract": ("Subtract", "A minus B.", lambda a, b: a - b),
    "math.multiply": ("Multiply", "A times B.", lambda a, b: a * b),
    "math.divide": ("Divide", "A divided by B; 0 when B is 0.", _divide),
}

_COMPARISONS: dict[str, tuple[str, str, Callable[[float, float], bool]]] = {
    "compare.less": ("Less than", "A is below B.", lambda a, b: a < b),
    "compare.less_equal": ("Less or equal", "A is not above B.", lambda a, b: a <= b),
    "compare.greater": ("Greater than", "A is above B.", lambda a, b: a > b),
    "compare.greater_equal": ("Greater or equal", "A is not below B.", lambda a, b: a >= b),
    "compare.equal": ("Equal", "A is the same number as B.", lambda a, b: a == b),
}


def _binary(operation: Callable[[Any, Any], Any]) -> NodeFunction:
    def run(ctx: NodeContext) -> None:
        ctx.set("result", operation(ctx.input("a"), ctx.input("b")))

    return run


def _math_nodes() -> list[NodeDescription]:
    nodes = [
        _pure(node_id, title, "Math", tooltip, (pin("a", "float"), pin("b", "float")), (pin("result", "float"),),
              _binary(operation))
        for node_id, (title, tooltip, operation) in _ARITHMETIC.items()
    ]
    nodes += [
        _pure(node_id, title, "Compare", tooltip, (pin("a", "float"), pin("b", "float")), (pin("result", "bool"),),
              _binary(operation))
        for node_id, (title, tooltip, operation) in _COMPARISONS.items()
    ]
    nodes += [
        _pure("compare.text_equal", "Same text", "Compare", "A and B are the same text.",
              (pin("a", "string"), pin("b", "string")), (pin("result", "bool"),), _binary(lambda a, b: a == b)),
        _pure("logic.and", "And", "Logic", "True when both are true.",
              (pin("a", "bool"), pin("b", "bool")), (pin("result", "bool"),), _binary(lambda a, b: a and b)),
        _pure("logic.or", "Or", "Logic", "True when at least one is true.",
              (pin("a", "bool"), pin("b", "bool")), (pin("result", "bool"),), _binary(lambda a, b: a or b)),
        _pure("logic.not", "Not", "Logic", "True when the input is false.",
              (pin("value", "bool"),), (pin("result", "bool"),), lambda ctx: ctx.set("result", not ctx.input("value"))),
    ]
    return nodes


# --- Variables, text, debug --------------------------------------------------------------------


def _variable_name(ctx: NodeContext) -> str:
    return str(ctx.property(VARIABLE_PROPERTY))


def _get_variable(ctx: NodeContext) -> None:
    ctx.set("value", ctx.get_variable(_variable_name(ctx)))


def _set_variable(ctx: NodeContext) -> None:
    name = _variable_name(ctx)
    ctx.set_variable(name, ctx.input("value"))
    ctx.set("value", ctx.get_variable(name))


def _format_text(ctx: NodeContext) -> None:
    template = ctx.input("template")
    ctx.set("result", str(template).format(a=ctx.input("a"), b=ctx.input("b"), c=ctx.input("c")))


def _variable_nodes() -> list[NodeDescription]:
    # The value pins are floats here; for a node that names a variable they take the variable's type.
    chosen = (PropertyDescription(VARIABLE_PROPERTY, "string", "", "The variable to read or set."),)
    return [
        NodeDescription(
            "variable.get", "Get variable", "Variables", "The value of a variable.",
            NodeKind.PURE, (), (pin("value", "float"),), _get_variable, uses_variable=True, properties=chosen,
        ),
        NodeDescription(
            "variable.set", "Set variable", "Variables", "Gives a variable a new value.",
            NodeKind.ACTION, (exec_in(), pin("value", "float")), (exec_out(), pin("value", "float")), _set_variable,
            uses_variable=True, properties=chosen,
        ),
    ]


def _text_and_debug_nodes() -> list[NodeDescription]:
    return [
        _pure("text.concat", "Join text", "Text", "A followed by B. Numbers become text.",
              (pin("a", "string"), pin("b", "string")), (pin("result", "string"),), _binary(lambda a, b: a + b)),
        _pure("text.format", "Format text", "Text",
              "The template with {a}, {b} and {c} replaced by the inputs. Numbers become text.",
              (pin("template", "string", "{a} {b} {c}"), pin("a", "string"), pin("b", "string"), pin("c", "string")),
              (pin("result", "string"),), _format_text),
        _action("debug.log", "Log", "Debug", "Adds a line to the run's log.",
                (pin("text", "string", "Hello"),), (exec_out(),), lambda ctx: ctx.log(str(ctx.input("text")))),
    ]


def register(registry: NodeRegistry) -> None:
    """Add the standard nodes to ``registry``."""
    for description in (*_flow_nodes(), *_math_nodes(), *_variable_nodes(), *_text_and_debug_nodes()):
        registry.register(description)


def palette(registry: NodeRegistry) -> list[dict[str, Any]]:
    """Every kind in ``registry`` as plain data (id, title, category, pins), for documentation."""

    def describe(pins: tuple[PinDescription, ...]) -> list[dict[str, Any]]:
        return [
            {"name": p.name, "type": str(p.type), **({"default": p.default} if p.default is not None else {})}
            for p in pins
        ]

    return [
        {
            "id": d.id,
            "title": d.title,
            "category": d.category,
            "tooltip": d.tooltip,
            "kind": str(d.kind),
            "inputs": describe(d.inputs),
            "outputs": describe(d.outputs),
        }
        for d in registry.all()
    ]
