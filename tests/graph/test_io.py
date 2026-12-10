import json

import pytest

from citygate.graph import Graph, GraphLoadError, load_graph, save_graph, write_graph
from tests.graph.helpers import Scene


def sample_scene(registry) -> Scene:
    scene = Scene(registry)
    scene.graph.add_variable("surge", "float", 1.5)
    scene.graph.add_variable("label", "string", "plan")
    get = scene.variable("variable.get", "surge")
    add = scene.add("math.add", b=2.0)
    scene.wire(get, "value", add, "a")
    log = scene.then("debug.log")
    scene.wire(add, "result", log, "text")
    return scene


def test_saved_graphs_have_xcom123_shape(registry):
    saved = save_graph(sample_scene(registry).graph)
    assert saved["version"] == 1
    assert saved["variables"][0] == {"name": "surge", "type": "float", "value": {"t": "float", "v": 1.5}}
    start, get, add, _log = saved["nodes"]
    assert start == {"id": 1, "type": "event.start", "x": 0.0, "y": 0.0}
    assert get["properties"] == {"variable": {"t": "string", "v": "surge"}}
    assert add["inputs"] == {"1": {"t": "float", "v": 2.0}}  # pins by index: "b" is input 1
    assert {"from": [1, 0], "to": [4, 0]} in saved["connections"]
    assert saved["nextId"] == 5


def test_a_saved_graph_loads_back_as_the_same_graph_and_the_same_text(registry, tmp_path):
    original = sample_scene(registry).graph
    saved = save_graph(original)
    assert save_graph(load_graph(saved, registry)) == saved

    path = tmp_path / "g.json"
    write_graph(original, path)
    assert save_graph(load_graph(path, registry)) == saved
    assert save_graph(load_graph(str(path), registry)) == saved
    assert json.loads(path.read_text(encoding="utf-8")) == saved


def test_the_text_of_a_graph_does_not_depend_on_the_order_it_was_built_in(registry):
    def build(order):
        graph = Graph()
        ids = {name: graph.add_node(kind) for name, kind in order}
        graph.connect(registry, ids["start"], "then", ids["log"], "exec")
        return graph

    forward = build([("start", "event.start"), ("log", "debug.log")])
    saved = save_graph(forward)
    shuffled = load_graph({**saved, "nodes": list(reversed(saved["nodes"]))}, registry)
    assert save_graph(shuffled) == saved


def test_ids_are_not_reused_after_a_reload(registry):
    graph = load_graph({"version": 1, "nextId": 40, "nodes": [{"id": 3, "type": "event.start"}]}, registry)
    assert graph.add_node("debug.log") == 40


def test_artifacts_are_never_stored(registry):
    from tests.graph.helpers import scenarios

    graph = Graph()
    node = graph.add_node("test.sink")
    graph.find_node(node).input_values[1] = scenarios(1.0)
    with pytest.raises(ValueError, match="cannot be saved"):
        save_graph(graph)


def test_numbers_json_cannot_hold_are_saved_as_zero(registry):
    graph = Graph()
    graph.add_variable("x", "float", float("inf"))
    saved = save_graph(graph)
    json.dumps(saved, allow_nan=False)  # would raise on inf or nan
    assert saved["variables"][0]["value"]["v"] == 0.0


def test_loading_lists_every_problem(registry):
    damaged = {
        "version": 1,
        "variables": [{"name": "v", "type": "Forecast"}],
        "nodes": [
            {"id": 1, "type": "event.start"},
            {"id": 2, "type": "no.such.kind"},
            {"id": 3, "type": "math.add", "inputs": {"0": {"t": "float", "v": "high"}}},
            {"id": 1, "type": "event.start"},
            {"type": "debug.log"},
        ],
        "connections": [{"from": [1, 0], "to": [9, 0]}, {"from": "bad"}],
    }
    with pytest.raises(GraphLoadError) as caught:
        load_graph(damaged, registry)
    text = "\n".join(caught.value.problems)
    for expected in ("variable 'v' has type 'Forecast'", "node 1 is in the file twice", "needs a positive integer",
                     "'high' is not a float", "needs 'from' and 'to'", "'no.such.kind' is not known", "not there"):
        assert expected in text


def test_loading_validates_against_the_registry(registry):
    document = {"version": 1, "nodes": [{"id": 1, "type": "math.add"}, {"id": 2, "type": "flow.branch"}],
                "connections": [{"from": [1, 0], "to": [2, 1]}]}
    with pytest.raises(GraphLoadError, match="cannot be turned into a bool"):
        load_graph(document, registry)


@pytest.mark.parametrize("document", [{}, {"version": 2}, {"version": 1, "nodes": 3}])
def test_a_file_that_is_not_a_graph_is_refused(registry, document):
    with pytest.raises(GraphLoadError):
        load_graph(document, registry)


def test_a_missing_or_unparsable_file_is_refused(registry, tmp_path):
    with pytest.raises(GraphLoadError, match="cannot read"):
        load_graph(tmp_path / "missing.json", registry)
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(GraphLoadError, match="not a graph file"):
        load_graph(tmp_path / "bad.json", registry)


def test_values_round_trip_with_their_types(registry):
    graph = Graph()
    node = graph.add_node("debug.log", properties={"flag": True, "count": 3, "name": "x", "ratio": 0.25})
    loaded = load_graph(save_graph(graph) | {}, registry)
    held = loaded.find_node(node).properties
    assert held == {"flag": True, "count": 3, "name": "x", "ratio": 0.25}
    assert {name: type(v) for name, v in held.items()} == {"flag": bool, "count": int, "name": str, "ratio": float}
