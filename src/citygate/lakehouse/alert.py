"""The alert text for a source that failed the quality gate."""

from __future__ import annotations

from collections.abc import Sequence

from citygate.lakehouse.gate import CheckResult


def format_alert(source: str, batch_id: str, checks: Sequence[CheckResult]) -> str:
    """Name every failed check of ``checks``; the caller passes only checks it wants counted."""
    failed = [check for check in checks if not check.passed]
    lines = [f"QUALITY ALERT: source {source} (batch {batch_id}) failed {len(failed)} of {len(checks)} checks."]
    lines += [f"  FAILED {check.name}: {check.detail}" for check in failed]
    lines.append("The source is quarantined. Its gold tables were not rebuilt and still hold the last good load.")
    return "\n".join(lines)
