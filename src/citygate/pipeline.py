"""The decision cycle: the graph that runs the whole twin, and the function that runs a graph.

``build_decision_cycle`` writes the graph in code against the live node registry, so a
wire to a pin that does not exist fails here rather than in a hand-edited JSON file.
``graphs/decision_cycle.json`` is its saved form (``citygate graph build`` rewrites it,
and a test checks the two agree). People edit or copy the JSON to make what-if graphs;
XCOM123 kept its gameplay graphs the same way.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from citygate.core.run import RunContext
from citygate.core.settings import Settings
from citygate.core.warehouse import Warehouse
from citygate.forecast.scenarios import DEFAULT_WEATHER_YEARS
from citygate.graph import Graph, GraphRunResult, load_graph, run_graph
from citygate.graph.model import NodeRegistry
from citygate.registry import build_registry

GRAPHS_DIR = Path(__file__).resolve().parents[2] / "graphs"
DECISION_CYCLE = GRAPHS_DIR / "decision_cycle.json"

# The what-if knobs of the decision cycle: name -> (type, default, what it means).
VARIABLES: dict[str, tuple[str, Any, str]] = {
    "storm_surge_m": ("float", 0.0, "storm surge at the coast in metres; 0 means no storm"),
    "storm_month_index": ("int", 4, "plan month the storm hits, 0 = September; 4 is January"),
    "flood_risk_scale": (
        "float", 1.0, "multiplier on the chance of each storm-surge state; 0 means no flood risk",
    ),
    "uptake_scale": ("float", 1.0, "multiplier on expected program enrolment; 0 turns the programs off"),
    "temperature_shift_f": ("float", 0.0, "degrees F added to every weather year in the scenarios; negative is colder"),
    "weather_year_count": ("int", DEFAULT_WEATHER_YEARS, "recent complete weather years the scenarios replay"),
    "trend_weather_years": ("bool", False, "move each replayed weather year along the warming trend to the plan year"),
}

# Each analysis step in Exec order, and the artifact pins it reads from earlier steps:
# (node type, {input pin: (producing node type, output pin)}). Every step also reads the lakehouse build.
STEPS: tuple[tuple[str, dict[str, tuple[str, str]]], ...] = (
    ("forecast.train", {}),
    ("forecast.scenarios", {"forecast": ("forecast.train", "forecast")}),
    ("docs.index", {}),
    ("docs.supply_terms", {"index": ("docs.index", "index")}),
    ("assets.health", {}),
    ("vision.inspect", {}),
    ("hazard.flood", {}),
    ("assets.capacity", {
        "health": ("assets.health", "health"),
        "findings": ("vision.inspect", "findings"),
        "flood": ("hazard.flood", "flood"),
    }),
    ("recsys.recommend", {}),
    ("recsys.uptake", {"recommendations": ("recsys.recommend", "recommendations")}),
    ("decision.plan", {
        "scenarios": ("forecast.scenarios", "scenarios"),
        "adjustment": ("recsys.uptake", "adjustment"),
        "terms": ("docs.supply_terms", "terms"),
        "capacity": ("assets.capacity", "capacity"),
    }),
    ("decision.variance", {}),
    ("report.brief", {
        "plan": ("decision.plan", "plan"),
        "forecast": ("forecast.train", "forecast"),
        "scenarios": ("forecast.scenarios", "scenarios"),
        "capacity": ("assets.capacity", "capacity"),
        "adjustment": ("recsys.uptake", "adjustment"),
        "terms": ("docs.supply_terms", "terms"),
        "health": ("assets.health", "health"),
        "findings": ("vision.inspect", "findings"),
        "flood": ("hazard.flood", "flood"),
        "recommendations": ("recsys.recommend", "recommendations"),
        "variance": ("decision.variance", "variance"),
    }),
)

# Which step input each what-if variable feeds.
VARIABLE_INPUTS: dict[str, tuple[str, str]] = {
    "storm_surge_m": ("hazard.flood", "surge_m"),
    "storm_month_index": ("hazard.flood", "storm_month_index"),
    "flood_risk_scale": ("hazard.flood", "flood_risk_scale"),
    "uptake_scale": ("recsys.uptake", "uptake_scale"),
    "temperature_shift_f": ("forecast.scenarios", "temperature_shift_f"),
    "weather_year_count": ("forecast.scenarios", "weather_year_count"),
    "trend_weather_years": ("forecast.scenarios", "trend_weather_years"),
}

COLUMN_WIDTH = 260.0


def build_decision_cycle(registry: NodeRegistry) -> Graph:
    """Start, generate the world, build the lakehouse, and run every step only if the quality gate passed."""
    graph = Graph()
    for name, (pin_type, default, _) in VARIABLES.items():
        graph.add_variable(name, pin_type, default)

    start = graph.add_node("event.start", 0, 0)
    world = graph.add_node("world.generate", COLUMN_WIDTH, 0)
    lakehouse = graph.add_node("lakehouse.build", 2 * COLUMN_WIDTH, 0)
    gate = graph.add_node("flow.branch", 3 * COLUMN_WIDTH, 0)
    graph.connect(registry, start, "then", world, "exec")
    graph.connect(registry, world, "then", lakehouse, "exec")
    graph.connect(registry, lakehouse, "then", gate, "exec")
    graph.connect(registry, lakehouse, "passed", gate, "condition")

    failed = graph.add_node("flow.fail", 4 * COLUMN_WIDTH, 200)
    graph.set_input(registry, failed, "message", "Quality gate failed: the plan was not run. See quality_runs.")
    graph.connect(registry, gate, "false", failed, "exec")

    ids: dict[str, int] = {}
    x_of: dict[str, float] = {}
    previous, previous_pin = gate, "true"
    for column, (node_type, reads) in enumerate(STEPS, start=4):
        x_of[node_type] = column * COLUMN_WIDTH
        node = graph.add_node(node_type, x_of[node_type], 0)
        ids[node_type] = node
        graph.connect(registry, previous, previous_pin, node, "exec")
        graph.connect(registry, lakehouse, "build", node, "lakehouse")
        for input_pin, (source_type, output_pin) in reads.items():
            graph.connect(registry, ids[source_type], output_pin, node, input_pin)
        previous, previous_pin = node, "then"

    for row, (name, (node_type, input_pin)) in enumerate(VARIABLE_INPUTS.items()):
        getter = graph.add_node("variable.get", x_of[node_type], -200 - 120 * row, properties={"variable": name})
        graph.connect(registry, getter, "value", ids[node_type], input_pin)

    done = graph.add_node("debug.log", (len(STEPS) + 4) * COLUMN_WIDTH, 0)
    graph.set_input(registry, done, "text", "Decision cycle finished: see the brief in data/out.")
    graph.connect(registry, previous, previous_pin, done, "exec")
    return graph


@dataclass
class PipelineRun:
    result: GraphRunResult
    run: RunContext


def run_pipeline(
    settings: Settings,
    graph_path: Path = DECISION_CYCLE,
    variables: dict[str, Any] | None = None,
    warehouse: Warehouse | None = None,
) -> PipelineRun:
    """Run a saved graph against the warehouse in ``settings`` (or the one given) and return the run."""
    registry = build_registry()
    graph = load_graph(graph_path, registry)
    owned = warehouse is None
    warehouse = warehouse or Warehouse(settings.warehouse_path)
    run = RunContext(settings, warehouse, graph_name=graph_path.stem, variables=dict(variables or {}))
    try:
        result = run_graph(graph, registry, run)
    finally:
        if owned:
            warehouse.close()
    return PipelineRun(result, run)
