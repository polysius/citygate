"""The citygate command line."""

from __future__ import annotations

import argparse
import sys

from citygate.core.settings import Settings


def _cmd_world(args: argparse.Namespace, settings: Settings) -> int:
    from citygate.world import generate_world

    written = generate_world(settings, args.modules or None)
    for module, paths in written.items():
        print(f"{module}: {len(paths)} file(s)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="citygate", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    world = commands.add_parser("world", help="write the seeded synthetic sources under data/synthetic")
    world.add_argument("modules", nargs="*", help="only these generators (default: all)")
    world.set_defaults(handler=_cmd_world)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args, Settings.from_env())


if __name__ == "__main__":
    sys.exit(main())
