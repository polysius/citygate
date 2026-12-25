"""The lakehouse node: runs the build and hands every other module its LakehouseBuild."""

from __future__ import annotations

from citygate.graph.model import NodeContext, NodeDescription, NodeKind, NodeRegistry, exec_in, exec_out, pin
from citygate.lakehouse.build import alerts, build_lakehouse


def _run(ctx: NodeContext) -> None:
    build = build_lakehouse(ctx.run.settings, ctx.run.warehouse)
    for alert in alerts(build, ctx.run.warehouse):
        ctx.log(alert)
    ctx.set("build", build)
    ctx.set("passed", build.passed)


def register(registry: NodeRegistry) -> None:
    registry.register(NodeDescription(
        id="lakehouse.build", title="Build lakehouse", category="Lakehouse",
        tooltip="Load every source into bronze, clean it to silver, gate quality and build gold and marts.",
        kind=NodeKind.ACTION,
        inputs=(exec_in(),),
        outputs=(exec_out(), pin("build", "LakehouseBuild"), pin("passed", "bool")),
        run=_run,
    ))
