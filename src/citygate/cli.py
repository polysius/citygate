"""The citygate command line.

    citygate demo                         generate the world, run the decision cycle, print the result
    citygate run --set storm_surge_m=2.5  run a graph with what-if variables
    citygate ask "which plan month has the highest nomination?"   ask the twin (add --live for Claude)
    citygate learn                        play one Academy session about how the twin works
    citygate console                      browse the latest run in a terminal UI
    citygate results                      run the decision cycle and its what-ifs, and write RESULTS.md
    citygate chart plan                   draw a chart inline (PNG in Ghostty, kitty or WezTerm)
    citygate serve --port 8000            serve the latest run over HTTP
    citygate graph build                  rewrite graphs/decision_cycle.json from the node registry
    citygate graph palette                list every kind of node
    citygate world                        write the seeded synthetic sources only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from citygate.core.settings import Settings

console = Console()


def _parse_assignments(pairs: list[str]) -> dict[str, str]:
    variables = {}
    for pair in pairs:
        name, sep, value = pair.partition("=")
        if not sep or not name:
            raise SystemExit(f"--set expects name=value, got {pair!r}")
        variables[name.strip()] = value.strip()
    return variables


def _cmd_world(args: argparse.Namespace, settings: Settings) -> int:
    from citygate.world import generate_world

    for module, paths in generate_world(settings, args.modules or None).items():
        console.print(f"{module}: {len(paths)} file(s)")
    return 0


def _cmd_graph_build(args: argparse.Namespace, settings: Settings) -> int:
    from citygate.graph import write_graph
    from citygate.pipeline import DECISION_CYCLE, build_decision_cycle
    from citygate.registry import build_registry

    write_graph(build_decision_cycle(build_registry()), DECISION_CYCLE)
    console.print(f"wrote {DECISION_CYCLE}")
    return 0


def _cmd_graph_palette(args: argparse.Namespace, settings: Settings) -> int:
    from citygate.registry import build_registry

    table = Table("node", "kind", "inputs", "outputs", title="citygate nodes")
    for description in build_registry():
        pins = [", ".join(f"{p.name}:{p.type}" for p in group) for group in (description.inputs, description.outputs)]
        table.add_row(description.id, description.kind.value, *pins)
    console.print(table)
    return 0


def _print_log(lines: list[str]) -> None:
    for line in lines:
        console.print(f"[dim]{line}[/dim]")


def _cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    from citygate.graph import GraphError, GraphRunError
    from citygate.pipeline import DECISION_CYCLE, run_pipeline
    from citygate.summary import print_run_summary

    graph_path = Path(args.graph) if args.graph else DECISION_CYCLE
    try:
        outcome = run_pipeline(settings, graph_path, _parse_assignments(args.set))
    except GraphError as error:
        # Raised before the run starts: an unknown variable or a value of the wrong type.
        console.print(f"[red]{error}[/red]")
        return 2
    except GraphRunError as error:
        # The log so far holds what explains the failure, such as the quality alerts.
        _print_log(error.result.log)
        console.print(f"[red]run failed:[/red] {error}")
        return 1
    _print_log(outcome.result.log)
    print_run_summary(settings, outcome.run.run_id, console)
    return 0 if outcome.result.status == "ok" else 1


def _cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    from citygate.ask import build_agent
    from citygate.core.warehouse import Warehouse

    if not _require_warehouse(settings):
        return 1
    with Warehouse(settings.warehouse_path, read_only=True) as warehouse:
        answer = build_agent(warehouse, live=args.live).ask(" ".join(args.question))
    console.print(f"[dim]mode: {answer.mode}  status: {answer.status}[/dim]")
    if answer.sql:
        console.print(f"[dim]{answer.sql}[/dim]")
    if answer.rows:
        table = Table(*answer.columns)
        for row in answer.rows[:20]:
            table.add_row(*(str(value) for value in row))
        console.print(table)
    console.print(answer.text or answer.error)
    for citation in answer.citations:
        console.print(f"[dim]  source: {citation.doc_id}, page {citation.page}[/dim]")
    return 0 if not answer.error else 1


def _cmd_learn(args: argparse.Namespace, settings: Settings) -> int:
    from datetime import date

    from citygate.academy.play import play
    from citygate.core.warehouse import Warehouse

    if not _require_warehouse(settings):
        return 1
    with Warehouse(settings.warehouse_path, read_only=True) as warehouse:
        play(settings, warehouse, input, console.print, date.today())
    return 0


def _cmd_console(args: argparse.Namespace, settings: Settings) -> int:
    from citygate.console.app import CitygateConsole

    CitygateConsole(settings, live=args.live).run()
    return 0


def _cmd_serve(args: argparse.Namespace, settings: Settings) -> int:
    import uvicorn

    from citygate.serve.app import create_app

    uvicorn.run(create_app(settings, live=args.live), host="127.0.0.1", port=args.port)
    return 0


def _cmd_chart(args: argparse.Namespace, settings: Settings) -> int:
    from citygate.console.chart_command import show_chart

    return show_chart(settings, args.chart, console, png_path=Path(args.png) if args.png else None)


def _cmd_results(args: argparse.Namespace, settings: Settings) -> int:
    from citygate.results import ResultsError, write_results

    data_dir = Path(args.data_dir) if args.data_dir else None
    console.print("running the decision cycle six times, the baseline and five what-ifs; this takes a few minutes")
    try:
        write_results(Path(args.out), data_dir, settings.real_dir)
    except ResultsError as error:
        console.print(f"[red]{error}[/red]")
        return 1
    console.print(f"wrote {args.out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="citygate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    world = commands.add_parser("world", help="write the seeded synthetic sources under data/synthetic")
    world.add_argument("modules", nargs="*", help="only these generators (default: all)")
    world.set_defaults(handler=_cmd_world)

    for name, help_text in (("run", "run a decision graph"), ("demo", "run the decision cycle end to end")):
        run = commands.add_parser(name, help=help_text)
        run.add_argument("--graph", help="a saved graph (default: graphs/decision_cycle.json)")
        run.add_argument("--set", action="append", default=[], metavar="NAME=VALUE", help="override a graph variable")
        run.set_defaults(handler=_cmd_run)

    ask = commands.add_parser("ask", help="ask a question about the twin's data or filings")
    ask.add_argument("question", nargs="+")
    ask.add_argument("--live", action="store_true", help="ask Claude (needs the llm extra and credentials)")
    ask.set_defaults(handler=_cmd_ask)

    commands.add_parser("learn", help="play one Academy session").set_defaults(handler=_cmd_learn)

    console_command = commands.add_parser("console", help="open the terminal console on the latest run")
    console_command.add_argument("--live", action="store_true", help="the Ask tab asks Claude")
    console_command.set_defaults(handler=_cmd_console)

    serve = commands.add_parser("serve", help="serve the HTTP API on 127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--live", action="store_true", help="POST /ask asks Claude (needs the llm extra)")
    serve.set_defaults(handler=_cmd_serve)

    chart = commands.add_parser("chart", help="draw a chart of the latest run (an inline image in Ghostty)")
    chart.add_argument("chart", choices=("plan", "forecast"))
    chart.add_argument("--png", metavar="FILE", help="write the PNG to FILE instead of drawing it")
    chart.set_defaults(handler=_cmd_chart)

    results = commands.add_parser("results", help="write RESULTS.md from a fresh run and its what-if runs")
    results.add_argument("--out", default="RESULTS.md", metavar="FILE")
    results.add_argument("--data-dir", metavar="DIR", help="where the runs write (default: a temporary folder)")
    results.set_defaults(handler=_cmd_results)

    graph = commands.add_parser("graph", help="build or inspect graphs")
    graph_commands = graph.add_subparsers(dest="graph_command", required=True)
    graph_commands.add_parser("build", help="rewrite graphs/decision_cycle.json").set_defaults(handler=_cmd_graph_build)
    graph_commands.add_parser("palette", help="list every kind of node").set_defaults(handler=_cmd_graph_palette)
    return parser


def _use_utf8_output() -> None:
    """Write UTF-8 even where Windows defaults to cp1252, so charts and tables never fail to print."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def _require_warehouse(settings: Settings) -> bool:
    """Commands that read a run need the warehouse a run writes; say so plainly when it is missing."""
    if settings.warehouse_path.exists():
        return True
    console.print("[red]No warehouse yet: run `citygate demo` first.[/red]")
    return False


def main(argv: list[str] | None = None) -> int:
    _use_utf8_output()
    args = build_parser().parse_args(argv)
    return args.handler(args, Settings.from_env())


if __name__ == "__main__":
    sys.exit(main())
