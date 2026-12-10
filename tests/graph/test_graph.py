import pytest

from citygate.graph import Graph, GraphError, PinRef, validate
from citygate.graph.graph import Connection, has_errors


def messages(issues, *, errors: bool):
    return [i.message for i in issues if i.is_error is errors]


def test_a_wire_must_fit_what_it_carries(registry):
    graph = Graph()
    add = graph.add_node("math.add")
    branch = graph.add_node("flow.branch")
    text = graph.add_node("text.concat")
    make = graph.add_node("test.make")
    wants_forecast = graph.add_node("test.wants_forecast")
    sink = graph.add_node("test.sink")

    assert "float cannot be turned into a bool" in graph.why_not_connect(registry, add, "result", branch, "condition")
    assert "string cannot be turned into a float" in graph.why_not_connect(registry, text, "result", add, "a")
    assert "Execution pins" in graph.why_not_connect(registry, add, "result", branch, "exec")
    assert "ScenarioSet cannot be turned into a Forecast" in graph.why_not_connect(
        registry, make, "out", wants_forecast, "forecast"
    )
    assert graph.why_not_connect(registry, make, "out", sink, "source") == ""
    assert graph.why_not_connect(registry, add, "result", text, "a") == ""  # a number may become text


def test_a_refused_wire_leaves_the_graph_unchanged(registry):
    graph = Graph()
    add = graph.add_node("math.add")
    branch = graph.add_node("flow.branch")
    with pytest.raises(GraphError, match="bool"):
        graph.connect(registry, add, "result", branch, "condition")
    assert graph.connections == []


def test_pins_must_exist_and_a_node_cannot_wire_to_itself(registry):
    graph = Graph()
    add = graph.add_node("math.add")
    other = graph.add_node("math.add")
    assert "no output pin named 'nope'" in graph.why_not_connect(registry, add, "nope", other, "a")
    assert "no input pin named 'nope'" in graph.why_not_connect(registry, add, "result", other, "nope")
    assert "itself" in graph.why_not_connect(registry, add, "result", add, "a")
    assert "not there" in graph.why_not_connect(registry, add, "result", 99, "a")


def test_an_input_takes_one_wire_and_an_exec_output_leads_one_way(registry):
    graph = Graph()
    first, second, add = (graph.add_node("math.add") for _ in range(3))
    graph.connect(registry, first, "result", add, "a")
    graph.connect(registry, second, "result", add, "a")
    assert graph.connection_into(PinRef(add, 0)).source == PinRef(second, 0)

    start = graph.add_node("event.start")
    log_a, log_b = graph.add_node("debug.log"), graph.add_node("debug.log")
    graph.connect(registry, start, "then", log_a, "exec")
    graph.connect(registry, start, "then", log_b, "exec")
    assert [c.target.node for c in graph.connections_from(PinRef(start, 0))] == [log_b]
    # a data output may feed many inputs
    graph.connect(registry, first, "result", add, "b")
    assert len(graph.connections_from(PinRef(first, 0))) == 1


def test_no_wire_may_make_a_loop_of_exec_wires(registry):
    graph = Graph()
    one, two, three = (graph.add_node("debug.log") for _ in range(3))
    graph.connect(registry, one, "then", two, "exec")
    graph.connect(registry, two, "then", three, "exec")
    assert "loop" in graph.why_not_connect(registry, three, "then", one, "exec")
    assert "itself" in graph.why_not_connect(registry, one, "then", one, "exec")


def test_no_wire_may_make_a_loop_between_pure_nodes(registry):
    graph = Graph()
    one, two, three = (graph.add_node("math.add") for _ in range(3))
    graph.connect(registry, one, "result", two, "a")
    graph.connect(registry, two, "result", three, "a")
    assert "loop" in graph.why_not_connect(registry, three, "result", one, "a")


def test_a_data_wire_around_an_action_is_not_a_loop(registry):
    # An action's outputs are stored and read, so the loop's index may feed a pure node that feeds the loop's own input.
    graph = Graph()
    loop = graph.add_node("flow.for_loop")
    add = graph.add_node("math.add")
    graph.connect(registry, loop, "index", add, "a")
    assert graph.why_not_connect(registry, add, "result", loop, "last") == ""


def test_removing_a_node_removes_its_wires(registry):
    graph = Graph()
    start = graph.add_node("event.start")
    log = graph.add_node("debug.log")
    graph.connect(registry, start, "then", log, "exec")
    graph.remove_node(log)
    assert graph.connections == []
    assert graph.find_node(log) is None


def test_node_ids_are_not_reused_after_a_removal(registry):
    graph = Graph()
    first = graph.add_node("event.start")
    graph.remove_node(first)
    assert graph.add_node("event.start") != first


def test_variables_have_primitive_types_and_unique_names():
    graph = Graph()
    graph.add_variable("surge", "float", 2)
    assert graph.find_variable("surge").initial == 2.0
    with pytest.raises(GraphError, match="already declared"):
        graph.add_variable("surge", "float")
    with pytest.raises(GraphError, match="cannot have type"):
        graph.add_variable("plan", "SupplyPlan")


def test_validation_names_the_node_and_the_problem(registry):
    graph = Graph()
    graph.add_node("event.start")
    unknown = graph.add_node("not.a.kind")
    no_variable = graph.add_node("variable.get")
    issues = validate(graph, registry)
    assert any(i.node_id == unknown and "not known" in i.message for i in issues)
    assert any(i.node_id == no_variable and "variable that exists" in i.message for i in issues)
    assert has_errors(issues)


def test_validation_catches_wires_a_damaged_file_can_hold(registry):
    graph = Graph()
    start = graph.add_node("event.start")
    one, two = graph.add_node("debug.log"), graph.add_node("debug.log")
    graph.connections += [
        Connection(PinRef(start, 0), PinRef(one, 0)),
        Connection(PinRef(start, 0), PinRef(two, 0)),  # two wires out of one Exec output
        Connection(PinRef(start, 0), PinRef(99, 0)),  # to a node that is not there
    ]
    errors = messages(validate(graph, registry), errors=True)
    assert "An execution output leads to more than one node." in errors
    assert any("not there" in e for e in errors)

    clash = Graph()
    left, right, add = (clash.add_node("math.add") for _ in range(3))
    clash.connections += [Connection(PinRef(left, 0), PinRef(add, 0)), Connection(PinRef(right, 0), PinRef(add, 0))]
    assert "More than one wire goes into the same input." in messages(validate(clash, registry), errors=True)


def test_validation_warns_about_nodes_that_never_run(registry):
    graph = Graph()
    graph.add_node("debug.log")
    warnings = messages(validate(graph, registry), errors=False)
    assert any("Nothing starts" in w for w in warnings)
    assert any("never runs" in w for w in warnings)
    assert not has_errors(validate(graph, registry))


def test_a_property_of_the_wrong_type_is_a_warning(registry):
    graph = Graph()
    graph.add_variable("x", "float")
    graph.add_node("event.start")
    graph.add_node("variable.get", properties={"variable": 3})
    issues = validate(graph, registry)
    assert any("is not a string" in i.message and not i.is_error for i in issues)
    assert any("variable that exists" in i.message and i.is_error for i in issues)


def test_variable_nodes_take_the_pin_types_of_their_variable(registry):
    graph = Graph()
    graph.add_variable("label", "string", "x")
    get = graph.add_node("variable.get", properties={"variable": "label"})
    log = graph.add_node("debug.log")
    assert graph.why_not_connect(registry, get, "value", log, "text") == ""  # a string into a string
    add = graph.add_node("math.add")
    assert "string cannot be turned into a float" in graph.why_not_connect(registry, get, "value", add, "a")
