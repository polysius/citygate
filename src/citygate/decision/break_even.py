"""How far one input has to move before the service target (R2) can be met.

The sensitivity table shows which inputs carry the verdict across the target within one fixed step. Here each of
those inputs is moved, alone, until the target is in reach. Two break-evens are found for each:

* the ceiling's: every weather year and surge state could be served to the target on its own, choosing the
  commitments with the year and the surge known (capacity_bound.py),
* a plan's: one set of commitments meets the target in every case (solve_supply_plan with a service floor).

The first can be no larger than the second.

A move is made by the MovableInput of the sensitivity table, so it means here what it means there. In
particular, scaling the contracted pipeline capacity also scales the take-or-pay obligation and what each
overhaul takes from the pipeline. That is intended: it is a different contract, not spare pipe at the old price.

ASSUMPTION: the target never gets harder to meet as a move grows, that is with more capacity or less demand.
Surplus gas can always be resold, so a larger take-or-pay volume does not block service. The searches below
rely on it, and tests/decision/test_break_even.py checks it on a small case.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum

import pandas as pd

from citygate.decision.capacity_bound import lowest_ceiling_served_fraction
from citygate.decision.optimisation import ServiceFloorError, SolvedPlan, solve_supply_plan
from citygate.decision.planning import SERVICE_TARGET
from citygate.decision.sensitivity import INPUTS, PIPELINE_CAPACITY, MovableInput, PlanInputs
from citygate.report.fmt import joined

UP = "up"
DOWN = "down"
DEMAND_LEVEL = "Demand level"
# The inputs that can carry the verdict across the target, and the way each has to move to help.
DIRECTIONS = {
    PIPELINE_CAPACITY: UP,
    "Storage capacity": UP,
    "Peaking capacity": UP,
    "Storage withdrawal limit": UP,
    DEMAND_LEVEL: DOWN,
}

# Moves are searched as whole numbers of this step, so the answers carry no rounding drift.
MOVE_PRECISION = 0.001
_FIRST_UPPER_STEPS = 100  # 10%
_LARGEST_STEPS = 500  # 50%
LARGEST_MOVE = _LARGEST_STEPS * MOVE_PRECISION

FOUND = "found"
PLAN_AT_MOST = "plan found, a smaller move may do"  # the solver could not rule out the next smaller one
BEYOND_LARGEST = f"beyond {LARGEST_MOVE:.0%}"
UNKNOWN = "solver could not tell"

COLUMNS = (
    "input", "source", "direction", "ceiling_move", "plan_move", "cost_musd", "added_cost_musd", "relative_gap",
    "status",
)


class _Verdict(Enum):
    MET = "a plan was found"
    IMPOSSIBLE = "proved infeasible"
    UNDECIDED = "no plan found and none ruled out"


@dataclass(frozen=True)
class _Probe:
    """Whether a plan meets the target at one move."""

    verdict: _Verdict
    plan: SolvedPlan | None = None


def break_even_table(inputs: PlanInputs, time_limit_seconds: float | None = None) -> pd.DataFrame:
    """One row for each input of ``DIRECTIONS``, with its two break-even moves (``COLUMNS``).

    A move is a share of today's value, up or down as ``direction`` says. ``cost_musd`` is the expected cost of
    the cheapest plan found that meets the target at ``plan_move``, and ``added_cost_musd`` is that less the cost
    of today's optimised plan. A figure that was not found is blank, and ``status`` says why.
    """
    baseline = solve_supply_plan(
        inputs.demand(), inputs.prices, inputs.assumptions(), time_limit_seconds=time_limit_seconds
    )
    movable = {one.name: one for one in INPUTS}
    rows = [
        _row(inputs, movable[name], direction, baseline.expected_cost_musd, time_limit_seconds)
        for name, direction in DIRECTIONS.items()
    ]
    table = pd.DataFrame(rows, columns=list(COLUMNS))
    numbers = ["ceiling_move", "plan_move", "cost_musd", "added_cost_musd", "relative_gap"]
    table[numbers] = table[numbers].astype(float)
    return table


def _row(
    inputs: PlanInputs,
    movable: MovableInput,
    direction: str,
    baseline_cost_musd: float,
    time_limit_seconds: float | None,
) -> dict:
    sign = 1 if direction == UP else -1

    def moved(steps: int) -> PlanInputs:
        return movable.scaled(inputs, 1 + sign * steps * MOVE_PRECISION)

    row = {"input": movable.name, "source": movable.source, "direction": direction, "status": BEYOND_LARGEST}
    ceiling_steps = _ceiling_break_even(moved)
    if ceiling_steps is None:
        return row
    row["ceiling_move"] = ceiling_steps * MOVE_PRECISION

    def probe(steps: int) -> _Probe:
        return _probe_plan(moved(steps), time_limit_seconds)

    row["status"], plan_steps, plan = _plan_break_even(probe, ceiling_steps)
    if plan is None:
        return row
    return row | {
        "plan_move": plan_steps * MOVE_PRECISION,
        "cost_musd": plan.expected_cost_musd,
        "added_cost_musd": plan.expected_cost_musd - baseline_cost_musd,
        "relative_gap": plan.relative_gap,
    }


def _ceiling_break_even(moved: Callable[[int], PlanInputs]) -> int | None:
    """The fewest steps at which the ceiling reaches the target in every case; None beyond the largest move.

    By the monotonicity assumption a case that reaches the target at some move reaches it at every larger one, so
    each probe solves only the cases still short at the lower end of the bracket.
    """
    today = moved(0)
    every_case = [
        (year, state)
        for year in range(len(today.demand_before_programs))
        for state in range(len(today.assumptions().states()))
    ]
    short = _cases_short_of_target(today, every_case)
    if not short:
        return 0

    low, high = 0, _FIRST_UPPER_STEPS
    while still_short := _cases_short_of_target(moved(high), short):
        if high == _LARGEST_STEPS:
            return None
        low, high, short = high, min(2 * high, _LARGEST_STEPS), still_short
    while high - low > 1:
        middle = (low + high) // 2
        if still_short := _cases_short_of_target(moved(middle), short):
            low, short = middle, still_short
        else:
            high = middle
    return high


def _cases_short_of_target(inputs: PlanInputs, cases: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Which of these (weather year, surge state) cases cannot be served to the target."""
    demand = inputs.demand()
    assumptions = inputs.assumptions()
    states = assumptions.states()

    def ceiling(year: int, state: int) -> float:
        only_this_state = replace(assumptions, surge_states=(replace(states[state], probability=1.0),))
        return lowest_ceiling_served_fraction(demand[[year]], only_this_state)

    return [case for case in cases if ceiling(*case) < SERVICE_TARGET]


def _probe_plan(inputs: PlanInputs, time_limit_seconds: float | None) -> _Probe:
    try:
        plan = solve_supply_plan(
            inputs.demand(), inputs.prices, inputs.assumptions(),
            time_limit_seconds=time_limit_seconds, service_floor=SERVICE_TARGET,
        )
    except ServiceFloorError:
        return _Probe(_Verdict.IMPOSSIBLE)
    except RuntimeError:
        # The solver stopped with neither a plan nor a proof, as it does when the time limit runs out.
        return _Probe(_Verdict.UNDECIDED)
    return _Probe(_Verdict.MET, plan)


def _plan_break_even(probe: Callable[[int], _Probe], ceiling_steps: int) -> tuple[str, int | None, SolvedPlan | None]:
    """``(status, steps, plan)`` for the fewest steps at which a plan is found that meets the target.

    No plan can meet it below the ceiling's break-even, so the search starts there and widens in doubling
    strides until a plan turns up, then bisects. A move the solver could not decide is searched above, and the
    status says so if that leaves the answer open.
    """
    low, low_verdict = ceiling_steps - 1, _Verdict.IMPOSSIBLE
    high, stride = ceiling_steps, 1
    while (at_high := probe(high)).verdict is not _Verdict.MET:
        if high == _LARGEST_STEPS:
            return (BEYOND_LARGEST if at_high.verdict is _Verdict.IMPOSSIBLE else UNKNOWN), None, None
        low, low_verdict = high, at_high.verdict
        high, stride = min(ceiling_steps + stride, _LARGEST_STEPS), 2 * stride
    while high - low > 1:
        middle = (low + high) // 2
        at_middle = probe(middle)
        if at_middle.verdict is _Verdict.MET:
            high, at_high = middle, at_middle
        else:
            low, low_verdict = middle, at_middle.verdict
    status = FOUND if low_verdict is _Verdict.IMPOSSIBLE else PLAN_AT_MOST
    return status, high, at_high.plan


# --- The RESULTS section -------------------------------------------------------------------------

# Money differences smaller than this print as $0.0M, as in the rest of RESULTS.
_NO_DIFFERENCE_MUSD = 0.05


def break_even_section(table: pd.DataFrame, baseline_cost_musd: float) -> str:
    """The markdown for RESULTS, from the table of ``break_even_table``. Inputs needing the least move come first."""
    ordered = table.sort_values(["plan_move", "ceiling_move"], kind="stable")
    header = [
        "Input", "Data", "Smallest move for each case on its own", "Smallest move for one plan",
        "Cost of that plan ($M), fitted years", "Change from the optimised plan", "Search result",
    ]
    lines = [header, ["---"] * len(header), *[_table_row(row) for row in ordered.itertuples()]]
    markdown_table = "\n".join("| " + " | ".join(cells) + " |" for cells in lines)
    return "\n\n".join([
        "#### How far today's assumptions are from R2",
        _paragraph(ordered, baseline_cost_musd),
        markdown_table,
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
    moves = [
        f"{row.plan_move:.1%} {'more' if row.direction == UP else 'less'} {_noun(row.input)}"
        for row in ties.itertuples()
    ]
    sentence = f"The smallest move found that lets one plan meet {target} is {joined(moves)}"
    if len(ties) == 1:
        change = best["added_cost_musd"]
        compared = (
            "within $0.1M of" if abs(change) < _NO_DIFFERENCE_MUSD
            else f"${abs(change):,.1f}M {'above' if change > 0 else 'below'}"
        )
        sentence += (
            f". That plan costs ${best['cost_musd']:,.1f}M, {compared} the ${baseline_cost_musd:,.1f}M of the "
            "optimised plan on today's inputs"
        )
    return sentence + "."


def _noun(name: str) -> str:
    return "demand" if name == DEMAND_LEVEL else name.lower()


def _table_row(row) -> list[str]:
    sign = "+" if row.direction == UP else "-"

    def move(value: float) -> str:
        if pd.isna(value):
            return ""
        return "none needed" if value == 0 else f"{sign}{value:.1%}"

    cost = "" if pd.isna(row.cost_musd) else f"{row.cost_musd:,.1f}"
    return [
        row.input, row.source,
        move(row.ceiling_move), move(row.plan_move), cost, _change(row.added_cost_musd), row.status,
    ]


def _change(amount_musd: float) -> str:
    if pd.isna(amount_musd):
        return ""
    if abs(amount_musd) < _NO_DIFFERENCE_MUSD:
        return "less than $0.1M"
    return f"{'+' if amount_musd >= 0 else '-'}${abs(amount_musd):,.1f}M"
