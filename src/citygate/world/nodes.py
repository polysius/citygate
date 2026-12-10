"""The node that writes the seeded synthetic world before the lakehouse loads it."""

from __future__ import annotations

from citygate.graph.model import NodeContext, NodeDescription, NodeKind, NodeRegistry, exec_in, exec_out
from citygate.world import generate_world


def _generate(ctx: NodeContext) -> None:
    written = generate_world(ctx.run.settings)
    for module, paths in written.items():
        ctx.log(f"world.generate: {module} wrote {len(paths)} file(s)")


def register(registry: NodeRegistry) -> None:
    registry.register(NodeDescription(
        id="world.generate",
        title="Generate synthetic world",
        category="World",
        tooltip="Write every synthetic source (fleet, telemetry, photos, customers, filings) from the seed.",
        kind=NodeKind.ACTION,
        inputs=(exec_in(),),
        outputs=(exec_out(),),
        run=_generate,
    ))
