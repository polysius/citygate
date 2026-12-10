"""Saving and loading graphs in XCOM123's JSON shape.

    {"version": 1, "nextId": 3,
     "variables": [{"name": "x", "type": "float", "value": {"t": "float", "v": 1.5}}],
     "nodes": [{"id": 1, "type": "event.start", "x": 0, "y": 0,
                "inputs": {"1": {"t": "int", "v": 4}}, "properties": {"variable": {"t": "string", "v": "x"}}}],
     "connections": [{"from": [1, 0], "to": [2, 0]}]}

Pins are addressed by index into the pins of the node's kind. Artifacts are never stored: a
typed-in value is always a bool, int, float or string. The text does not depend on the order
the graph was built in, so two saves of the same graph are the same text.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from citygate.graph.graph import Connection, Graph, InvalidGraphError, Node, PinRef, validate
from citygate.graph.model import NodeRegistry, PinType, Primitive, Value
from citygate.graph.values import STORABLE_TYPES, convert, type_of

FILE_VERSION = 1

# Returned by _read_value for a damaged value, which was already reported, so it is left out of the graph.
_DAMAGED: Any = object()


class GraphLoadError(InvalidGraphError):
    """A graph file that cannot be used, with every problem found in it."""


# --- Saving ------------------------------------------------------------------------------------


def _number(value: float) -> float:
    # JSON cannot hold infinity or not-a-number, so those are saved as 0, which is also what is read back.
    return value if math.isfinite(value) else 0.0


def _value_to_json(value: Value, what: str) -> dict[str, Any]:
    pin_type = type_of(value)
    if pin_type not in STORABLE_TYPES:
        raise ValueError(f"{what}: a {pin_type} cannot be saved in a graph file; only bool, int, float and string")
    stored = _number(value) if isinstance(value, float) else value
    return {"t": str(pin_type), "v": stored}


def save_graph(graph: Graph) -> dict[str, Any]:
    """The graph as a JSON-ready dict. ``json.dumps`` it to write a file."""
    nodes = []
    for node in sorted(graph.nodes, key=lambda n: n.id):
        entry: dict[str, Any] = {"id": node.id, "type": node.type, "x": _number(node.x), "y": _number(node.y)}
        if node.input_values:
            entry["inputs"] = {
                str(index): _value_to_json(value, f"node {node.id} input {index}")
                for index, value in sorted(node.input_values.items())
            }
        if node.properties:
            entry["properties"] = {
                name: _value_to_json(value, f"node {node.id} property {name!r}")
                for name, value in sorted(node.properties.items())
            }
        nodes.append(entry)
    wires = sorted(graph.connections, key=lambda c: (c.target, c.source))
    return {
        "version": FILE_VERSION,
        "nextId": graph.next_id,
        "variables": [
            {"name": v.name, "type": str(v.type), "value": _value_to_json(convert(v.initial, v.type), v.name)}
            for v in graph.variables
        ],
        "nodes": nodes,
        "connections": [{"from": list(c.source), "to": list(c.target)} for c in wires],
    }


def write_graph(graph: Graph, path: Path | str) -> None:
    Path(path).write_text(json.dumps(save_graph(graph), indent=2) + "\n", encoding="utf-8")


# --- Loading -----------------------------------------------------------------------------------


def load_graph(source: Mapping[str, Any] | Path | str, registry: NodeRegistry) -> Graph:
    """Read a graph from a path or a dict, and check it against ``registry``.

    Raises GraphLoadError listing every problem: what could not be read, and what ``validate``
    reports as an error (unknown kinds, wires that do not fit, a missing variable).
    """
    document = _read_document(source)
    problems: list[str] = []
    graph = _build_graph(document, problems)
    if graph is not None:
        problems.extend(
            f"node {issue.node_id}: {issue.message}" for issue in validate(graph, registry) if issue.is_error
        )
    if problems:
        raise GraphLoadError(problems)
    assert graph is not None
    return graph


def _read_document(source: Mapping[str, Any] | Path | str) -> Mapping[str, Any]:
    if isinstance(source, Mapping):
        return source
    path = Path(source)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise GraphLoadError([f"cannot read {path}: {error.strerror or error}"]) from error
    except json.JSONDecodeError as error:
        raise GraphLoadError([f"{path} is not a graph file: {error}"]) from error


def _build_graph(document: Mapping[str, Any], problems: list[str]) -> Graph | None:
    if not isinstance(document, Mapping) or "version" not in document:
        problems.append("this is not a graph file: it has no version")
        return None
    if document["version"] != FILE_VERSION:
        saved = document["version"]
        problems.append(f"this graph was saved as version {saved!r}; this program reads version {FILE_VERSION}")
        return None
    graph = Graph()
    for entry in _list_of(document, "variables", problems):
        _read_variable(graph, entry, problems)
    for entry in _list_of(document, "nodes", problems):
        _read_node(graph, entry, problems)
    for entry in _list_of(document, "connections", problems):
        _read_connection(graph, entry, problems)
    next_id = document.get("nextId")
    if isinstance(next_id, int) and not isinstance(next_id, bool):
        graph.next_id = max(graph.next_id, next_id)
    return graph


def _list_of(document: Mapping[str, Any], key: str, problems: list[str]) -> list[Any]:
    found = document.get(key, [])
    if not isinstance(found, list):
        problems.append(f"{key!r} must be a list")
        return []
    return found


def _mapping_of(entry: Mapping[str, Any], key: str, what: str, problems: list[str]) -> Mapping[str, Any]:
    found = entry.get(key) or {}
    if not isinstance(found, Mapping):
        problems.append(f"{what}: {key!r} must be an object")
        return {}
    return found


def _read_value(entry: Any, what: str, problems: list[str]) -> Value:
    """A ``{"t": ..., "v": ...}`` value, or _DAMAGED (after reporting) when it is not one."""
    if not isinstance(entry, Mapping) or "t" not in entry or "v" not in entry:
        problems.append(f"{what}: a value needs a type 't' and a content 'v'")
        return _DAMAGED
    pin_type, content = entry["t"], entry["v"]
    expected: dict[PinType, tuple[type, ...]] = {
        Primitive.BOOL: (bool,),
        Primitive.INT: (int,),
        Primitive.FLOAT: (int, float),
        Primitive.STRING: (str,),
    }
    if pin_type not in expected:
        problems.append(f"{what}: {pin_type!r} is not a type a value can have")
        return _DAMAGED
    is_number_type = pin_type in (Primitive.INT, Primitive.FLOAT)
    if not isinstance(content, expected[pin_type]) or (is_number_type and isinstance(content, bool)):
        problems.append(f"{what}: {content!r} is not a {pin_type}")
        return _DAMAGED
    return float(content) if pin_type == Primitive.FLOAT else content


def _read_variable(graph: Graph, entry: Any, problems: list[str]) -> None:
    if not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str):
        problems.append("a variable needs a name")
        return
    name = entry["name"]
    what = f"variable {name!r}"
    pin_type = entry.get("type")
    if pin_type not in STORABLE_TYPES:
        problems.append(f"{what} has type {pin_type!r}; use one of {list(STORABLE_TYPES)}")
        return
    initial = _read_value(entry["value"], what, problems) if "value" in entry else None
    if initial is _DAMAGED:
        initial = None
    if graph.find_variable(name) is not None:
        problems.append(f"{what} is declared twice")
        return
    graph.add_variable(name, pin_type, initial)


def _read_node(graph: Graph, entry: Any, problems: list[str]) -> None:
    node_id = entry.get("id") if isinstance(entry, Mapping) else None
    has_id = isinstance(node_id, int) and not isinstance(node_id, bool) and node_id >= 1
    if not has_id or not isinstance(entry.get("type"), str):
        problems.append(f"a node needs a positive integer 'id' and a text 'type': {entry!r}")
        return
    if graph.find_node(node_id) is not None:
        problems.append(f"node {node_id} is in the file twice")
        return
    x, y = entry.get("x", 0.0), entry.get("y", 0.0)
    if not all(isinstance(n, int | float) and not isinstance(n, bool) for n in (x, y)):
        problems.append(f"node {node_id}: 'x' and 'y' must be numbers")
        x = y = 0.0
    node = Node(node_id, entry["type"], float(x), float(y))
    for key, value in _mapping_of(entry, "inputs", f"node {node_id}", problems).items():
        if not key.isdigit():
            problems.append(f"node {node_id}: input {key!r} is not a pin index")
            continue
        read = _read_value(value, f"node {node_id} input {key}", problems)
        if read is not _DAMAGED:
            node.input_values[int(key)] = read
    for name, value in _mapping_of(entry, "properties", f"node {node_id}", problems).items():
        read = _read_value(value, f"node {node_id} property {name!r}", problems)
        if read is not _DAMAGED:
            node.properties[name] = read
    graph.add_loaded_node(node)


def _read_connection(graph: Graph, entry: Any, problems: list[str]) -> None:
    pins = [_read_pin(entry.get(side)) if isinstance(entry, Mapping) else None for side in ("from", "to")]
    if None in pins:
        problems.append(f"a wire needs 'from' and 'to' as [node, pin]: {entry!r}")
        return
    graph.connections.append(Connection(*pins))


def _read_pin(raw: Any) -> PinRef | None:
    if (
        isinstance(raw, list)
        and len(raw) == 2
        and all(isinstance(n, int) and not isinstance(n, bool) for n in raw)
    ):
        return PinRef(raw[0], raw[1])
    return None

