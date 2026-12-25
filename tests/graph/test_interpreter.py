import pytest

from citygate.core.settings import Settings
from citygate.graph import GraphError, GraphRunError, InvalidGraphError, run_graph
from citygate.graph.interpreter import MAX_CALL_DEPTH, MAX_PURE_DEPTH, MAX_STEPS, Interpreter
from citygate.graph.model import NodeDescription, NodeKind, exec_in, exec_out, pin
from tests.graph.helpers import Scene, level_of, scenarios


def artifact_ids(run, node_type: str) -> list[str]:
    frame = run.warehouse.query(
        "SELECT artifact_id FROM artifacts WHERE node_type = ? ORDER BY created_at", [node_type]
    )
    return frame["artifact_id"].tolist()


def lineage_of(run, artifact_id: str) -> set[str]:
    frame = run.warehouse.query(
        "SELECT consumed_artifact_id FROM lineage WHERE run_id = ? AND artifact_id = ?", [run.run_id, artifact_id]
    )
    return set(frame["consumed_artifact_id"])


def run_status(run) -> str:
    return run.warehouse.query("SELECT status FROM runs WHERE run_id = ?", [run.run_id])["status"][0]


# --- Execution order and data ------------------------------------------------------------------


def test_arithmetic_follows_the_wires_and_the_typed_values(registry, run):
    scene = Scene(registry)
    add = scene.add("math.add", a=2.0, b=3.0)
    multiply = scene.add("math.multiply", b=4.0)
    scene.wire(add, "result", multiply, "a")  # (2 + 3) * 4
    log = scene.then("debug.log")
    scene.wire(multiply, "result", log, "text")
    result = scene.run(run)
    assert result.status == "ok"
    assert result.log == ["20"]
    assert run_status(run) == "ok"


def test_actions_run_in_the_order_of_their_exec_wires(registry, run):
    scene = Scene(registry)
    for word in ("one", "two", "three"):
        scene.then("debug.log", text=word)
    assert scene.run(run).log == ["one", "two", "three"]


@pytest.mark.parametrize("condition", [True, False])
def test_a_branch_goes_one_way(registry, run, condition):
    scene = Scene(registry)
    branch = scene.then("flow.branch", condition=condition)
    yes, no = scene.add("debug.log", text="yes"), scene.add("debug.log", text="no")
    scene.wire(branch, "true", yes, "exec")
    scene.wire(branch, "false", no, "exec")
    assert scene.run(run).log == ["yes" if condition else "no"]


def test_a_sequence_runs_its_outputs_in_order(registry, run):
    scene = Scene(registry)
    sequence = scene.then("flow.sequence")
    for i in range(3):
        scene.wire(sequence, f"then_{i}", scene.add("debug.log", text=f"step {i}"), "exec")
    assert scene.run(run).log == ["step 0", "step 1", "step 2"]


def test_a_for_loop_runs_its_body_for_every_number_and_then_completes(registry, run):
    scene = Scene(registry)
    scene.graph.add_variable("total", "int", 0)
    loop = scene.then("flow.for_loop", first=1, last=10)
    get, set_ = scene.variable("variable.get", "total"), scene.variable("variable.set", "total")
    add, done = scene.add("math.add"), scene.add("debug.log")
    scene.wire(get, "value", add, "a")
    scene.wire(loop, "index", add, "b")
    scene.wire(add, "result", set_, "value")
    scene.wire(loop, "loop_body", set_, "exec")
    scene.wire(loop, "completed", done, "exec")
    scene.wire(get, "value", done, "text")
    assert scene.run(run).log == ["55"]


def test_a_loop_whose_first_is_above_its_last_skips_the_body(registry, run):
    scene = Scene(registry)
    loop = scene.then("flow.for_loop", first=5, last=1)
    scene.wire(loop, "loop_body", scene.add("debug.log", text="body"), "exec")
    scene.wire(loop, "completed", scene.add("debug.log", text="after"), "exec")
    assert scene.run(run).log == ["after"]


def test_comparison_and_logic_nodes_feed_a_branch(registry, run):
    scene = Scene(registry)
    less = scene.add("compare.less", a=1.0, b=2.0)
    negated = scene.add("logic.not")
    both = scene.add("logic.and", a=True)
    scene.wire(less, "result", negated, "value")
    scene.wire(negated, "result", both, "b")
    branch = scene.then("flow.branch")
    scene.wire(both, "result", branch, "condition")
    scene.wire(branch, "false", scene.add("debug.log", text="not (1 < 2) is false"), "exec")
    assert scene.run(run).log == ["not (1 < 2) is false"]


def test_text_nodes_turn_numbers_into_text(registry, run):
    scene = Scene(registry)
    add = scene.add("math.add", a=1.5, b=1.0)
    fmt = scene.add("text.format", template="{a} MMcf for {b}", b="Boston")
    scene.wire(add, "result", fmt, "a")
    joined = scene.add("text.concat", b="!")
    scene.wire(fmt, "result", joined, "a")
    log = scene.then("debug.log")
    scene.wire(joined, "result", log, "text")
    assert scene.run(run).log == ["2.5 MMcf for Boston!"]


def test_dividing_by_zero_gives_zero(registry, run):
    scene = Scene(registry)
    divide = scene.add("math.divide", a=5.0, b=0.0)
    log = scene.then("debug.log")
    scene.wire(divide, "result", log, "text")
    assert scene.run(run).log == ["0"]


def test_a_pure_node_is_worked_out_once_for_each_step(registry, run, pure_calls):
    scene = Scene(registry)
    counted = scene.add("test.counted")
    add = scene.add("math.add")
    scene.wire(counted, "result", add, "a")
    scene.wire(counted, "result", add, "b")
    first = scene.then("debug.log")
    scene.wire(add, "result", first, "text")
    second = scene.then("debug.log")
    scene.wire(counted, "result", second, "text")
    # Step one asks for it twice (through the sum) and gets one value; step two works it out afresh.
    assert scene.run(run).log == ["2", "2"]
    assert pure_calls == ["counted", "counted"]


def test_an_actions_outputs_hold_the_value_of_its_last_run(registry, run):
    scene = Scene(registry)
    loop = scene.then("flow.for_loop", first=1, last=3)
    in_body, after = scene.add("debug.log"), scene.add("debug.log")
    scene.wire(loop, "loop_body", in_body, "exec")
    scene.wire(loop, "completed", after, "exec")
    scene.wire(loop, "index", in_body, "text")
    scene.wire(loop, "index", after, "text")
    assert scene.run(run).log == ["1", "2", "3", "3"]  # the index still holds its last value after the loop


def test_the_random_source_is_seeded_by_the_run(registry, run, tmp_path):
    def draws(seed):
        scene = Scene(registry)
        for _ in range(3):
            scene.then("test.draw")
        run.settings = Settings(tmp_path, seed)
        return scene.run(run).log

    assert draws(7) == draws(7)
    assert draws(7) != draws(8)


# --- Limits ------------------------------------------------------------------------------------


def test_a_loop_that_would_never_end_is_stopped_at_the_step_limit(registry, run):
    scene = Scene(registry)
    scene.then("flow.for_loop", first=0, last=2**31 - 1)  # nothing in the body
    with pytest.raises(GraphRunError, match=f"Stopped after {MAX_STEPS} steps") as caught:
        scene.run(run)
    assert caught.value.node_type == "flow.for_loop"
    assert caught.value.result.status == "failed"
    assert caught.value.result.steps == MAX_STEPS
    assert run_status(run) == "failed"


def test_a_loop_with_a_body_is_stopped_too(registry, run):
    scene = Scene(registry)
    loop = scene.then("flow.for_loop", first=0, last=2**31 - 1)
    scene.wire(loop, "loop_body", scene.add("debug.log", text="tick"), "exec")
    with pytest.raises(GraphRunError) as caught:
        scene.run(run)
    assert 0 < len(caught.value.result.log) < MAX_STEPS


def test_branches_nested_too_deep_are_stopped(registry, run):
    scene = Scene(registry)
    previous = scene.then("flow.branch", condition=True)
    for _ in range(MAX_CALL_DEPTH + 36):
        following = scene.add("flow.branch", condition=True)
        scene.wire(previous, "true", following, "exec")
        previous = following
    with pytest.raises(GraphRunError, match=f"nested more than {MAX_CALL_DEPTH} deep"):
        scene.run(run)


def test_a_long_chain_of_computing_nodes_is_stopped(registry, run):
    scene = Scene(registry)
    log = scene.then("debug.log", text="must not run")
    previous = scene.add("math.add")
    scene.wire(previous, "result", log, "text")
    for _ in range(MAX_PURE_DEPTH + 50):
        following = scene.add("math.add")
        scene.wire(following, "result", previous, "a")
        previous = following
    with pytest.raises(GraphRunError, match=f"chained more than {MAX_PURE_DEPTH} deep") as caught:
        scene.run(run)
    assert caught.value.result.log == []


# --- Variables ---------------------------------------------------------------------------------


def test_variables_keep_their_values_and_convert_what_is_set_into_them(registry, run):
    scene = Scene(registry)
    scene.graph.add_variable("count", "int", 0)
    set_ = scene.then("variable.set", value=2.9)  # a float into an int variable
    scene.graph.set_property(set_, "variable", "count")
    get = scene.variable("variable.get", "count")
    log = scene.then("debug.log")
    scene.wire(get, "value", log, "text")
    assert scene.run(run).log == ["2"]


def test_a_variable_override_from_the_run_reaches_the_node_that_reads_it(registry, run):
    scene = Scene(registry)
    scene.graph.add_variable("storm_surge_m", "float", 1.0)
    get = scene.variable("variable.get", "storm_surge_m")
    log = scene.then("debug.log")
    scene.wire(get, "value", log, "text")

    assert scene.run(run).log == ["1"]
    run.variables["storm_surge_m"] = 2.5
    assert run_graph(scene.graph, registry, run).log == ["2.5"]


def test_an_override_given_as_text_is_read_as_the_variables_type(registry, run):
    scene = Scene(registry)
    scene.graph.add_variable("storm_surge_m", "float", 1.0)
    run.variables["storm_surge_m"] = "2.5"
    assert Interpreter(scene.graph, registry, run).variables == {"storm_surge_m": 2.5}
    run.variables["storm_surge_m"] = "high"
    with pytest.raises(GraphError, match="not a float"):
        Interpreter(scene.graph, registry, run)


def test_an_override_for_an_unknown_variable_lists_the_valid_ones(registry, run):
    scene = Scene(registry)
    scene.graph.add_variable("storm_surge_m", "float", 1.0)
    scene.graph.add_variable("peak_day_hdd", "float", 60.0)
    run.variables["storm_surge"] = 2.5
    expected = r"unknown variable\(s\) storm_surge; this graph has: peak_day_hdd, storm_surge_m"
    with pytest.raises(GraphError, match=expected):
        scene.run(run)
    assert run.warehouse.has_table("runs") is False  # nothing started


def test_an_override_changes_the_artifact_a_node_emits(registry, run):
    def emitted(surge: float) -> float:
        scene = Scene(registry)
        scene.graph.add_variable("surge", "float", 1.0)
        get = scene.variable("variable.get", "surge")
        make = scene.then("test.make")
        scene.wire(get, "value", make, "level")
        run.variables["surge"] = surge
        run.saved.clear()
        scene.run(run)
        return level_of(run.latest("ScenarioSet"))

    assert emitted(1.0) == 1.0
    assert emitted(2.5) == 2.5


# --- Artifacts and lineage ---------------------------------------------------------------------


def test_artifact_outputs_are_saved_with_lineage_equal_to_what_the_node_read(registry, run):
    scene = Scene(registry)
    make = scene.then("test.make", level=1.0)
    relay = scene.then("test.relay")
    scene.wire(make, "out", relay, "source")
    sink = scene.then("test.sink")
    scene.wire(relay, "out", sink, "source")
    assert scene.run(run).log == ["level 2"]

    (made,), (relayed,) = artifact_ids(run, "test.make"), artifact_ids(run, "test.relay")
    assert lineage_of(run, made) == set()
    assert lineage_of(run, relayed) == {made}
    saved = run.warehouse.query("SELECT node_id, node_type FROM artifacts WHERE artifact_id = ?", [relayed])
    assert (saved["node_id"][0], saved["node_type"][0]) == (relay, "test.relay")
    assert run.warehouse.query("SELECT count(*) AS n FROM art_demand_scenarios")["n"][0] == 2 * 12 * 2


def test_only_the_artifacts_a_node_read_count_as_its_inputs(registry, run):
    scene = Scene(registry)
    first = scene.then("test.make", level=1.0)
    second = scene.then("test.make", level=2.0)
    picked = scene.then("test.first_of")
    scene.wire(first, "out", picked, "a")
    scene.wire(second, "out", picked, "b")  # wired but never read
    scene.run(run)
    first_id, second_id = artifact_ids(run, "test.make")
    (result_id,) = artifact_ids(run, "test.first_of")
    assert lineage_of(run, result_id) == {first_id}
    assert second_id not in lineage_of(run, result_id)


def test_a_pure_node_saves_its_artifact_from_both_of_its_inputs(registry, run):
    scene = Scene(registry)
    first = scene.then("test.make", level=1.0)
    second = scene.then("test.make", level=2.0)
    merge = scene.add("test.merge")
    scene.wire(first, "out", merge, "a")
    scene.wire(second, "out", merge, "b")
    sink = scene.then("test.sink")
    scene.wire(merge, "out", sink, "source")
    assert scene.run(run).log == ["level 3"]
    first_id, second_id = artifact_ids(run, "test.make")
    (merged,) = artifact_ids(run, "test.merge")
    assert lineage_of(run, merged) == {first_id, second_id}


def test_an_artifact_passed_along_unchanged_is_not_saved_again(registry, run):
    scene = Scene(registry)
    make = scene.then("test.make")
    passed = scene.then("test.passthrough")
    scene.wire(make, "out", passed, "source")
    scene.run(run)
    assert len(artifact_ids(run, "test.make")) == 1
    assert artifact_ids(run, "test.passthrough") == []
    assert not run.warehouse.has_table("lineage")  # nothing was computed from anything


# --- Failure -----------------------------------------------------------------------------------


def test_a_failing_node_fails_the_run_and_says_which_node(registry, run):
    scene = Scene(registry)
    scene.then("debug.log", text="before")
    failing = scene.then("test.fail")
    scene.then("debug.log", text="after")
    with pytest.raises(GraphRunError, match="boom") as caught:
        scene.run(run)
    error = caught.value
    assert (error.node_id, error.node_type) == (failing, "test.fail")
    assert isinstance(error.__cause__, RuntimeError)
    result = error.result
    assert (result.status, result.failed_node_id, result.failed_node_type) == ("failed", failing, "test.fail")
    assert result.log == ["before"]
    assert "boom" in result.error
    assert run_status(run) == "failed"


def test_reading_an_action_that_has_not_run_fails_and_names_both_nodes(registry, run):
    scene = Scene(registry)
    reader = scene.then("test.sink")
    late = scene.then("test.make")
    scene.wire(late, "out", reader, "source")
    with pytest.raises(GraphRunError) as caught:
        scene.run(run)
    assert (caught.value.node_id, caught.value.node_type) == (reader, "test.sink")
    assert f"node {reader} (test.sink)" in str(caught.value)
    assert f"node {late} (test.make)" in str(caught.value)
    assert run_status(run) == "failed"


def test_reading_an_action_on_the_branch_not_taken_fails(registry, run):
    scene = Scene(registry)
    branch = scene.then("flow.branch", condition=False)
    skipped, reader = scene.add("test.make"), scene.add("test.sink")
    scene.wire(branch, "true", skipped, "exec")
    scene.wire(branch, "false", reader, "exec")
    scene.wire(skipped, "out", reader, "source")
    with pytest.raises(GraphRunError, match="has not run"):
        scene.run(run)


def test_a_pure_node_cannot_read_an_action_that_has_not_run(registry, run):
    scene = Scene(registry)
    log = scene.then("debug.log")
    index_plus_one = scene.add("math.add", b=1.0)
    loop = scene.then("flow.for_loop")
    scene.wire(loop, "index", index_plus_one, "a")
    scene.wire(index_plus_one, "result", log, "text")
    with pytest.raises(GraphRunError, match=r"flow\.for_loop.*has not run"):
        scene.run(run)


def test_a_fail_node_ends_the_run_as_failed_with_its_message(registry, run):
    scene = Scene(registry)
    branch = scene.then("flow.branch", condition=False)
    failing = scene.add("flow.fail", message="the gate stayed shut")
    scene.wire(branch, "false", failing, "exec")
    with pytest.raises(GraphRunError, match="the gate stayed shut") as caught:
        scene.run(run)
    assert (caught.value.node_id, caught.value.node_type) == (failing, "flow.fail")
    assert run_status(run) == "failed"


def test_a_failure_inside_a_branch_names_the_innermost_node(registry, run):
    scene = Scene(registry)
    branch = scene.then("flow.branch", condition=True)
    failing = scene.add("test.fail")
    scene.wire(branch, "true", failing, "exec")
    with pytest.raises(GraphRunError) as caught:
        scene.run(run)
    assert caught.value.node_id == failing


def test_a_node_that_sets_the_wrong_kind_of_artifact_fails_the_run(registry, run):
    registry.register(NodeDescription(
        "test.wrong", "Wrong", "Test", "", NodeKind.ACTION, (exec_in(),), (exec_out(), pin("out", "Forecast")),
        lambda ctx: ctx.set("out", scenarios(1.0)),
    ))
    scene = Scene(registry)
    scene.then("test.wrong")
    with pytest.raises(GraphRunError, match="a ScenarioSet into a Forecast"):
        scene.run(run)


def test_a_graph_with_errors_does_not_start_a_run(registry, run):
    scene = Scene(registry)
    scene.graph.add_node("not.a.kind")
    with pytest.raises(InvalidGraphError, match="not known"):
        scene.run(run)
    assert run.warehouse.has_table("runs") is False


def test_every_start_event_fires(registry, run):
    scene = Scene(registry)
    scene.then("debug.log", text="first")
    other = scene.graph.add_node("event.start")
    log = scene.add("debug.log", text="second")
    scene.wire(other, "then", log, "exec")
    assert scene.run(run).log == ["first", "second"]
