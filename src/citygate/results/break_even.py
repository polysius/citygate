"""How far today's assumptions are from R2: the break-even moves under "What moves the plan"."""

from __future__ import annotations

import pandas as pd

from citygate.decision.break_even import LARGEST_MOVE, MOVE_PRECISION, UP, move_words
from citygate.decision.planning import SERVICE_TARGET
from citygate.report.fmt import joined
from citygate.results.fmt import change_or_none, is_tie, markdown_table


def break_even_section(table: pd.DataFrame, baseline_cost_musd: float) -> str:
    """The subsection from a ``break_even_table``. Inputs needing the least move come first.

    The table is empty when the run's optimised plan meets the service target.
    """
    heading = "### How far today's assumptions are from R2"
    if table.empty:
        return f"{heading}\n\nThe optimised plan meets R2 on today's inputs, so no move was searched."
    ordered = table.sort_values(["plan_move", "ceiling_move"], kind="stable")
    header = [
        "Input", "Data", "Smallest move for each case on its own", "Smallest move for one plan",
        "Cost of that plan ($M), fitted years", "Change from the optimised plan", "Search result",
    ]
    return "\n\n".join([
        heading,
        _paragraph(ordered, baseline_cost_musd),
        markdown_table(header, [_table_row(row) for row in ordered.itertuples()]),
    ])


def _paragraph(ordered: pd.DataFrame, baseline_cost_musd: float) -> str:
    sentences = [
        _smallest_move_sentence(ordered, baseline_cost_musd),
        "The capacities and the withdrawal limit are assumptions, not data, so their margins are how far wrong one "
        "of them would have to be, on its own, to change the verdict.",
        _two_moves_sentence(ordered),
        "A change in cost includes what the move itself saves or adds, not only what meeting R2 costs.",
        "A move in pipeline capacity also moves the take-or-pay volume owed on it.",
    ]
    largest_gap = ordered["relative_gap"].max()
    if largest_gap > 0:
        sentences.append(
            f"The solver's time limit stopped some fits early, up to {largest_gap:.3%} above the optimum, so cost "
            "differences of that size may be solver noise."
        )
    return " ".join(sentences)


def _two_moves_sentence(ordered: pd.DataFrame) -> str:
    """What the two move columns mean, and whether one plan needed more than the cases taken one at a time."""
    meaning = (
        f"Moves are searched in steps of {MOVE_PRECISION:.1%}. The first move column lets the commitments differ by "
        "weather year and surge state, which no real plan can."
    )
    both = ordered.dropna(subset=["ceiling_move", "plan_move"])
    if both.empty:
        return meaning
    if (both["plan_move"] == both["ceiling_move"]).all():
        return f"{meaning} Here one plan needs no larger a move than that."
    return f"{meaning} Where one plan needs more, it has to serve every case without knowing the year."


def _smallest_move_sentence(ordered: pd.DataFrame, baseline_cost_musd: float) -> str:
    target = f"the {SERVICE_TARGET:.0%} worst-case target (R2)"
    planned = ordered.dropna(subset=["plan_move"])
    if planned.empty:
        return f"No single move searched, up to {LARGEST_MOVE:.0%}, gave a plan that meets {target}."
    best = planned.iloc[0]
    if best["plan_move"] == 0:
        return f"A plan meets {target} on today's inputs, so no move is needed."
    ties = planned[planned["plan_move"] == best["plan_move"]]
    moves = [f"{row.plan_move:.1%} {move_words(row.input, row.direction)}" for row in ties.itertuples()]
    sentence = f"The smallest move found that lets one plan meet {target} is {joined(moves)}"
    if len(ties) == 1:
        change = best["added_cost_musd"]
        compared = "within $0.1M of" if is_tie(change) else f"${abs(change):,.1f}M {'above' if change > 0 else 'below'}"
        sentence += (
            f". That plan costs ${best['cost_musd']:,.1f}M, {compared} the ${baseline_cost_musd:,.1f}M of the "
            "optimised plan on today's inputs"
        )
    return sentence + "."


def _table_row(row) -> list[str]:
    sign = "+" if row.direction == UP else "-"

    def move(value: float) -> str:
        if pd.isna(value):
            return ""
        return "none needed" if value == 0 else f"{sign}{value:.1%}"

    cost = "" if pd.isna(row.cost_musd) else f"{row.cost_musd:,.1f}"
    change = "" if pd.isna(row.added_cost_musd) else change_or_none(row.added_cost_musd)
    return [row.input, row.source, move(row.ceiling_move), move(row.plan_move), cost, change, row.status]
