"""Write "What moves the plan", the sensitivity of the plan to each input."""

from __future__ import annotations

import pandas as pd

from citygate.decision.sensitivity import BASELINE, NOMINATION_CHANGE_SHARE, PIPELINE_CAPACITY, STEP, SYNTHETIC
from citygate.report.fmt import joined
from citygate.report.sections_plan import SERVICE_TARGET
from citygate.results.fmt import NO_DIFFERENCE_MUSD, change_or_none, markdown_table, month_name, served
from citygate.results.readings import Tables


def sensitivity_section(tables: Tables) -> str:
    fits = tables["eval_sensitivity"]
    baseline = fits[fits["input"] == BASELINE].iloc[0]
    moved = _inputs_by_swing(fits, float(baseline["expected_cost_musd"]))
    rows = [
        [
            name, down["source"],
            f"{down['expected_cost_musd']:,.1f}", f"{up['expected_cost_musd']:,.1f}",
            served(down["lowest_served_fraction"]), served(up["lowest_served_fraction"]),
            _changed_commitments(down, up),
        ]
        for name, down, up in moved
    ]
    low, high = f"-{STEP:.0%}", f"+{STEP:.0%}"
    header = [
        "Input", "Data", f"Cost at {low} ($M), fitted years", f"Cost at {high} ($M), fitted years",
        f"Lowest single case served at {low}", f"Lowest single case served at {high}", "Commitments changed",
    ]
    lead = (
        f"Each input is moved {STEP:.0%} down and {STEP:.0%} up, the others held, and the optimised plan is fitted "
        f"again. A cost is that of the plan made knowing the moved value, not the cost of having been wrong about "
        f"it. The unmoved plan costs ${baseline['expected_cost_musd']:,.1f}M on the fitted years and serves "
        f"{served(baseline['lowest_served_fraction'])} in its lowest single case. A {STEP:.0%} move is a probe of "
        "each input, not an estimate of how uncertain it is."
    )
    note = (
        f"A commitment has changed when a month gains or loses peaking, an overhaul changes month or dates, or a "
        f"month's nomination differs by more than {NOMINATION_CHANGE_SHARE:.0%}."
    )
    findings = " ".join(
        sentence for sentence in (
            _largest_swings_sentence(moved, baseline), _both_ways_sentence(moved, baseline),
            _target_flip_sentence(moved, baseline),
        ) if sentence
    )
    return "\n\n".join([lead, markdown_table(header, rows), findings, f"{note}{_gap_note(fits)}"])


def _inputs_by_swing(fits: pd.DataFrame, baseline_cost: float) -> list[tuple[str, pd.Series, pd.Series]]:
    """``(input, row moved down, row moved up)``, the input whose cost moves furthest from the baseline first."""
    moved = [
        (name, rows.iloc[0], rows.iloc[1])
        for name, rows in fits[fits["input"] != BASELINE].sort_values("step").groupby("input", sort=False)
    ]

    def swing(entry) -> float:
        return max(abs(row["expected_cost_musd"] - baseline_cost) for row in entry[1:])

    return sorted(moved, key=lambda entry: (-swing(entry), entry[0]))


def _changed_commitments(down: pd.Series, up: pd.Series) -> str:
    ends = [(f"-{STEP:.0%}", _commitment_changes(down)), (f"+{STEP:.0%}", _commitment_changes(up))]
    return "; ".join(f"{end}: {changes}" for end, changes in ends if changes) or "none"


def _commitment_changes(fit: pd.Series) -> str:
    parts = []
    if fit["peaking_added"]:
        parts.append(f"peaking added in {joined([month_name(m) for m in fit['peaking_added']])}")
    if fit["peaking_dropped"]:
        parts.append(f"peaking dropped in {joined([month_name(m) for m in fit['peaking_dropped']])}")
    parts += [f"{asset_id} overhaul" for asset_id in fit["overhauls_moved"]]
    months = int(fit["nomination_months_moved"])
    if months:
        parts.append(f"nominations in {months} {'month' if months == 1 else 'months'}")
    return ", ".join(parts)


def _largest_swings_sentence(moved: list, baseline: pd.Series) -> str:
    """The two inputs that move cost most, and the synthetic one that moves it most when neither of them is it."""
    def described(name: str, down: pd.Series, up: pd.Series) -> str:
        changes = [change_or_none(row["expected_cost_musd"] - baseline["expected_cost_musd"]) for row in (down, up)]
        return f"{name.lower()} ({down['source']}, {changes[0]} at -{STEP:.0%} and {changes[1]} at +{STEP:.0%})"

    largest = moved[:2]
    sentence = f"Cost moves most with {joined([described(*entry) for entry in largest])}."
    if any(down["source"] == SYNTHETIC for _, down, _ in largest):
        return sentence
    synthetic = next((entry for entry in moved if entry[1]["source"] == SYNTHETIC), None)
    if synthetic is None:
        return sentence
    return f"{sentence} Among the synthetic inputs it moves most with {described(*synthetic)}."


def _both_ways_sentence(moved: list, baseline: pd.Series) -> str:
    """The inputs whose cost rises whichever way they move, so the unmoved value is near the cheapest."""
    base_cost = baseline["expected_cost_musd"]
    both_ways = [
        name for name, down, up in moved
        if all(row["expected_cost_musd"] - base_cost >= NO_DIFFERENCE_MUSD for row in (down, up))
    ]
    if not both_ways:
        return ""
    verb = "raises" if len(both_ways) == 1 else "raise"
    names = joined([both_ways[0], *(name.lower() for name in both_ways[1:])])
    sentence = f"{names} {verb} cost whichever way {'it moves' if len(both_ways) == 1 else 'they move'}."
    if PIPELINE_CAPACITY in both_ways:
        sentence += (
            " Less pipeline capacity leaves more demand to storage, peaking or going unserved, and more of it raises "
            "the take-or-pay bill, which is owed on the contracted capacity whether or not the gas is needed."
        )
    return sentence


def _target_flip_sentence(moved: list, baseline: pd.Series) -> str:
    """Which moves carry the lowest single case across the service target."""
    met = baseline["lowest_served_fraction"] >= SERVICE_TARGET
    flips = [
        f"{row['step']:+.0%} {name.lower()}"
        for name, *ends in moved
        for row in ends
        if (row["lowest_served_fraction"] >= SERVICE_TARGET) != met
    ]
    target = f"the {SERVICE_TARGET:.0%} worst-case target (R2)"
    if not flips:
        verdict = "meets" if met else "misses"
        return f"The unmoved plan {verdict} {target}, and none of these moves changes that."
    if met:
        return f"The unmoved plan meets {target}. Each of these moves alone makes it miss: {joined(flips)}."
    return f"The unmoved plan misses {target}. Each of these moves alone makes it meet the target: {joined(flips)}."


def _gap_note(fits: pd.DataFrame) -> str:
    """How far a fit the time limit stopped may sit above its optimum."""
    largest = float(fits["relative_gap"].max())
    if largest == 0:
        return ""
    cost = float(fits.loc[fits["relative_gap"].idxmax(), "expected_cost_musd"])
    return (
        f" The solver's time limit stopped some fits early, up to {largest:.3%} (about ${largest * cost:,.1f}M) "
        "above the optimum, so cost differences of that size may be solver noise."
    )
