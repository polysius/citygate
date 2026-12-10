"""Champion and challenger gate, ported from lstm-load-forecasting's promotion rule.

Models are tried from simplest to most complex. A challenger replaces the champion only when its
error is lower by at least ``MIN_RELATIVE_IMPROVEMENT``: complexity must pay for itself. It must also
have honest intervals: its 80 percent intervals must cover at least ``MIN_INTERVAL_COVERAGE`` of
backtest days. The supply plan and the brief both lean on the bands, and a model whose bands miss
two days in five would mislead them however good its point forecast is.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# A challenger's mean MASE must be below the champion's by this fraction (5 percent).
MIN_RELATIVE_IMPROVEMENT = 0.05
# A challenger's nominal 80 percent intervals must cover at least this share of backtest days.
MIN_INTERVAL_COVERAGE = 0.70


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
    coverage_by_model: Mapping[str, float] | None = None,
    min_coverage: float = MIN_INTERVAL_COVERAGE,
) -> tuple[str, list[Decision]]:
    """Walk ``complexity_order`` (simplest first) and return the champion and every decision made.

    With ``coverage_by_model``, a challenger whose intervals cover less than ``min_coverage`` is not
    promoted, whatever its error.
    """
    champion, decisions = complexity_order[0], []
    for challenger in complexity_order[1:]:
        coverage = None if coverage_by_model is None else coverage_by_model[challenger]
        if coverage is not None and coverage < min_coverage:
            reason = f"{challenger} intervals cover {coverage:.3f} < {min_coverage:.2f} of backtest days"
            decisions.append(Decision(challenger, champion, False, reason))
            continue
        decision = promotion_decision(
            challenger, champion, error_by_model[challenger], error_by_model[champion], min_improvement
        )
        decisions.append(decision)
        if decision.promote:
            champion = challenger
    return champion, decisions
