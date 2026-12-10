"""Champion and challenger gate, ported from lstm-load-forecasting's promotion rule.

Models are tried from simplest to most complex. A challenger replaces the champion only when its
error is lower by at least ``MIN_RELATIVE_IMPROVEMENT``: complexity must pay for itself.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# A challenger's mean MASE must be below the champion's by this fraction (5 percent).
MIN_RELATIVE_IMPROVEMENT = 0.05


@dataclass(frozen=True)
class Decision:
    challenger: str
    champion: str
    promote: bool
    reason: str


def promotion_decision(
    challenger: str, champion: str, challenger_error: float, champion_error: float,
    min_improvement: float = MIN_RELATIVE_IMPROVEMENT,
) -> Decision:
    """Lower error is better. Promote only on a clear margin."""
    if not math.isfinite(challenger_error):
        return Decision(challenger, champion, False, f"{challenger} error is not finite")
    needed = champion_error * (1.0 - min_improvement)
    if challenger_error < needed:
        reason = f"{challenger_error:.4f} < {needed:.4f} ({min_improvement:.0%} below {champion})"
        return Decision(challenger, champion, True, reason)
    reason = f"{challenger_error:.4f} >= {needed:.4f} ({min_improvement:.0%} below {champion})"
    return Decision(challenger, champion, False, reason)


def choose_champion(
    error_by_model: Mapping[str, float], complexity_order: Sequence[str],
    min_improvement: float = MIN_RELATIVE_IMPROVEMENT,
) -> tuple[str, list[Decision]]:
    """Walk ``complexity_order`` (simplest first) and return the champion and every decision made."""
    champion, decisions = complexity_order[0], []
    for challenger in complexity_order[1:]:
        decision = promotion_decision(
            challenger, champion, error_by_model[challenger], error_by_model[champion], min_improvement
        )
        decisions.append(decision)
        if decision.promote:
            champion = challenger
    return champion, decisions
