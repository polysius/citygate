"""The Mermaid drawing of a graph, and the copy of the decision cycle's drawing in docs/ARCHITECTURE.md."""

from __future__ import annotations

import pytest

from citygate.graph import Graph
from citygate.graph.mermaid import ARCHITECTURE_DOC, decision_cycle_diagram, to_mermaid, with_diagram
from citygate.graph.model import NodeRegistry
from citygate.registry import build_registry


@pytest.fixture(scope="module")
def citygate_nodes() -> NodeRegistry:
    return build_registry()


def test_the_architecture_doc_draws_the_saved_decision_cycle():
    document = ARCHITECTURE_DOC.read_text(encoding="utf-8")
    assert document == with_diagram(document, decision_cycle_diagram()), (
        "docs/ARCHITECTURE.md no longer draws graphs/decision_cycle.json; "
        "rewrite its diagram with `uv run python -m citygate.graph.mermaid`"
    )


def test_each_node_is_a_box_grouped_by_package_and_each_wire_an_arrow(citygate_nodes):
    graph = Graph()
    graph.add_variable("storm_surge_m", "float", 0.0)
    start = graph.add_node("event.start")
    lakehouse = graph.add_node("lakehouse.build")
    gate = graph.add_node("flow.branch")
    flood = graph.add_node("hazard.flood")
    surge = graph.add_node("variable.get", properties={"variable": "storm_surge_m"})
    graph.connect(citygate_nodes, start, "then", lakehouse, "exec")
    graph.connect(citygate_nodes, lakehouse, "then", gate, "exec")
    graph.connect(citygate_nodes, lakehouse, "passed", gate, "condition")
    graph.connect(citygate_nodes, gate, "true", flood, "exec")
    graph.connect(citygate_nodes, lakehouse, "build", flood, "lakehouse")
    graph.connect(citygate_nodes, surge, "value", flood, "surge_m")

    assert to_mermaid(graph, citygate_nodes) == "\n".join([
        "flowchart TB",
        '    n1["event.start"]',
        '    n3["flow.branch"]',
        '    n5["variable.get storm_surge_m"]',
        '    subgraph citygate_lakehouse ["citygate.lakehouse"]',
        '        n2["lakehouse.build"]',
        "    end",
        '    subgraph citygate_hazard ["citygate.hazard"]',
        '        n4["hazard.flood"]',
        "    end",
        "    n1 ==> n2",
        "    n2 ==> n3",
        "    n2 -->|LakehouseBuild| n4",
        "    n2 --> n3",
        "    n3 ==>|true| n4",
        "    n5 --> n4",
        "",
    ])
