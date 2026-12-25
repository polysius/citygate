import json

from citygate.graph import palette, register_standard_nodes
from citygate.graph.model import NodeKind, NodeRegistry

EXPECTED = {
    "event.start", "flow.branch", "flow.sequence", "flow.for_loop", "flow.fail",
    "math.add", "math.subtract", "math.multiply", "math.divide",
    "compare.less", "compare.equal", "logic.and", "logic.or", "logic.not",
    "variable.get", "variable.set", "text.format", "text.concat", "debug.log",
}


def test_the_standard_nodes_are_registered():
    registry = NodeRegistry()
    register_standard_nodes(registry)
    assert {d.id for d in registry} >= EXPECTED


def test_the_palette_describes_every_node_as_plain_data():
    registry = NodeRegistry()
    register_standard_nodes(registry)
    entries = {e["id"]: e for e in palette(registry)}
    assert len(entries) == len(registry)
    branch = entries["flow.branch"]
    assert (branch["title"], branch["category"], branch["kind"]) == ("Branch", "Flow", str(NodeKind.ACTION))
    assert [p["name"] for p in branch["inputs"]] == ["exec", "condition"]
    assert [(p["name"], p["type"]) for p in branch["outputs"]] == [("true", "exec"), ("false", "exec")]
    assert entries["flow.for_loop"]["inputs"][2] == {"name": "last", "type": "int", "default": 9}
    json.dumps(list(entries.values()))  # it is documentation data, so it must serialise
