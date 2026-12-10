import pytest

from citygate.core.contracts import ScenarioSet
from citygate.graph.model import NodeDescription, NodeKind, NodeRegistry, exec_in, exec_out, pin


def _noop(ctx):
    return None


def test_artifact_kinds_are_pin_types():
    assert pin("scenarios", "ScenarioSet").type == ScenarioSet.KIND
    with pytest.raises(ValueError, match="unknown type"):
        pin("x", "Vec3")


def test_pure_nodes_cannot_have_exec_pins():
    with pytest.raises(ValueError, match="pure"):
        NodeDescription("p", "P", "Test", "", NodeKind.PURE, (exec_in(),), (), _noop)


def test_actions_need_an_exec_input():
    with pytest.raises(ValueError, match="Exec input"):
        NodeDescription("a", "A", "Test", "", NodeKind.ACTION, (), (exec_out(),), _noop)


def test_registry_replaces_a_kind_with_the_same_id():
    registry = NodeRegistry()
    first = NodeDescription("e", "E", "Test", "", NodeKind.EVENT, (), (exec_out(),), _noop)
    second = NodeDescription("e", "E2", "Test", "", NodeKind.EVENT, (), (exec_out(),), _noop)
    registry.register(first)
    registry.register(second)
    assert len(registry) == 1
    assert registry.find("e").title == "E2"
