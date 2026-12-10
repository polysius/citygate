"""Fail the build when execution accuracy drops more than an allowed amount below a baseline.

    uv run python -m citygate.agent.regression --report report.json
    uv run python -m citygate.agent.regression --report report.json --write-baseline

The baseline file holds the accuracy of the last accepted run on the same questions:
    {"execution_accuracy": 1.0, "question_ids": ["q01", ...], "mode": "offline-benchmark"}
Rewrite it with ``--write-baseline`` after an intentional change.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

BASELINE_PATH = Path(__file__).with_name("baseline.json")
DEFAULT_MAX_DROP = 0.10  # ten percentage points of execution accuracy


def check(report: dict[str, Any], baseline: dict[str, Any], max_drop: float = DEFAULT_MAX_DROP) -> tuple[bool, str]:
    baseline_ids = baseline.get("question_ids")
    if baseline_ids is not None and baseline_ids != [row["id"] for row in report["per_question"]]:
        return False, "report ran different questions than the baseline; rerun the same subset or rewrite the baseline"
    if baseline.get("mode") not in (None, report.get("mode")):
        return False, f"report mode {report.get('mode')!r} differs from baseline mode {baseline['mode']!r}"
    current = report["summary"]["execution_accuracy"]
    previous = baseline["execution_accuracy"]
    drop = previous - current
    message = f"accuracy {current:.3f} vs baseline {previous:.3f} (drop {drop:+.3f}, allowed {max_drop:.3f})"
    return drop <= max_drop, message


def baseline_from(report: dict[str, Any]) -> dict[str, Any]:
    return {
        "execution_accuracy": report["summary"]["execution_accuracy"],
        "question_ids": [row["id"] for row in report["per_question"]],
        "mode": report["mode"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=BASELINE_PATH)
    parser.add_argument("--max-drop", type=float, default=DEFAULT_MAX_DROP)
    parser.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    if args.write_baseline:
        args.baseline.write_text(json.dumps(baseline_from(report), indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.baseline}")
        return 0
    if not args.baseline.exists():
        print(f"No baseline at {args.baseline}. Create one with --write-baseline.")
        return 1
    passed, message = check(report, json.loads(args.baseline.read_text(encoding="utf-8")), args.max_drop)
    print(("PASS: " if passed else "FAIL: ") + message)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
