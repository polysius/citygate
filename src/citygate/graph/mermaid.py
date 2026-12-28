"""Draw a saved graph as a Mermaid flowchart, so docs/ARCHITECTURE.md shows the decision cycle as it is.

    uv run python -m citygate.graph.mermaid

rewrites the diagram between the two marker comments in docs/ARCHITECTURE.md from
graphs/decision_cycle.json, and tests/graph/test_mermaid.py fails when the two disagree.

Each node is a box named by its kind. Exec wires, which say what runs next, are thick arrows.
Data wires are thin arrows, labelled with the artifact they carry. Nodes are grouped by the
package that registers their kind, except the runtime's own nodes (start, branch, variables, log),
which belong to no module's step.
"""

from __future__ import annotations

from pathlib import Path

from citygate.graph.graph import VARIABLE_PROPERTY, Connection, Graph, Node, pins_of
from citygate.graph.io import load_graph
from citygate.graph.model import NodeRegistry, Primitive, is_artifact_type
from citygate.pipeline import DECISION_CYCLE
from citygate.registry import build_registry

ARCHITECTURE_DOC = Path(__file__).resolve().parents[3] / "docs" / "ARCHITECTURE.md"
BEGIN_MARKER = "<!-- decision-cycle diagram: begin. Regenerate with `uv run python -m citygate.graph.mermaid` -->"
END_MARKER = "<!-- decision-cycle diagram: end -->"
RUNTIME_PACKAGE = "citygate.graph"


def to_mermaid(graph: Graph, registry: NodeRegistry) -> str:
    """The graph as a Mermaid flowchart: one box per node and one arrow per wire."""
    lines = ["flowchart TB"]
    groups: dict[str, list[str]] = {}
    for node in sorted(graph.nodes, key=lambda n: n.id):
        box = f'n{node.id}["{_label(node)}"]'
        package = _package(registry, node)
        if package == RUNTIME_PACKAGE:
            lines.append(f"    {box}")
        else:
            groups.setdefault(package, []).append(box)
    for package, boxes in groups.items():
        lines.append(f'    subgraph {package.replace(".", "_")} ["{package}"]')
        lines.extend(f"        {box}" for box in boxes)
        lines.append("    end")
    lines.extend(f"    {_arrow(graph, registry, wire)}" for wire in sorted(graph.connections))
    return "\n".join(lines) + "\n"


def _label(node: Node) -> str:
    variable = node.properties.get(VARIABLE_PROPERTY)
    return f"{node.type} {variable}" if variable else node.type


def _package(registry: NodeRegistry, node: Node) -> str:
    """``citygate.forecast`` for a kind whose function lives in ``citygate.forecast.nodes``."""
    description = registry.find(node.type)
    assert description is not None, f"node {node.id} has the unknown kind {node.type!r}"
    return description.run.__module__.rpartition(".")[0]


def _arrow(graph: Graph, registry: NodeRegistry, wire: Connection) -> str:
    source = graph.find_node(wire.source.node)
    assert source is not None, f"a wire starts at node {wire.source.node}, which is not in the graph"
    outputs = pins_of(graph, registry, source).outputs
    pin = outputs[wire.source.pin]
    start, end = f"n{wire.source.node}", f"n{wire.target.node}"
    if pin.type == Primitive.EXEC:
        # Name the Exec output only where there is a choice, as on a branch's true and false.
        exec_outputs = sum(p.type == Primitive.EXEC for p in outputs)
        return f"{start} ==>|{pin.name}| {end}" if exec_outputs > 1 else f"{start} ==> {end}"
    if is_artifact_type(pin.type):
        return f"{start} -->|{pin.type}| {end}"
    return f"{start} --> {end}"


def decision_cycle_diagram() -> str:
    """The Mermaid text of graphs/decision_cycle.json."""
    registry = build_registry()
    return to_mermaid(load_graph(DECISION_CYCLE, registry), registry)


def with_diagram(document: str, diagram: str) -> str:
    """``document`` with a Mermaid block holding ``diagram`` between the begin and end markers."""
    before, begin, rest = document.partition(BEGIN_MARKER)
    _, end, after = rest.partition(END_MARKER)
    if not begin or not end:
        raise ValueError(f"the document needs the lines {BEGIN_MARKER!r} and {END_MARKER!r}, in that order")
    return f"{before}{BEGIN_MARKER}\n```mermaid\n{diagram}```\n{END_MARKER}{after}"


def main() -> None:
    document = ARCHITECTURE_DOC.read_text(encoding="utf-8")
    ARCHITECTURE_DOC.write_text(with_diagram(document, decision_cycle_diagram()), encoding="utf-8", newline="\n")
    print(f"wrote the decision-cycle diagram into {ARCHITECTURE_DOC}")


if __name__ == "__main__":
    main()
