"""The alert text for a source that failed the quality gate."""

from __future__ import annotations

from collections.abc import Sequence

from citygate.lakehouse.gate import CheckResult


def format_alert(source: str, batch_id: str, checks: Sequence[CheckResult], *, kept_gold: Sequence[str]) -> str:
    """Name every failed check of ``checks``; the caller passes only checks it wants counted.

    ``kept_gold`` names the gold tables that exist from this source's earlier good loads.
    """
    failed = [check for check in checks if not check.passed]
    lines = [f"QUALITY ALERT: source {source} (batch {batch_id}) failed {len(failed)} of {len(checks)} checks."]
    lines += [f"  FAILED {check.name}: {check.detail}" for check in failed]
    if kept_gold:
        kept = ", ".join(kept_gold)
        lines.append(f"The source is quarantined. Not rebuilt, still holding the last good load: {kept}.")
    else:
        lines.append("The source is quarantined. It has no gold table from an earlier load to fall back on.")
    return "\n".join(lines)
