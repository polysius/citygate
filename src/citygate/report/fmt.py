"""Small formatters shared by the sections."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from citygate.report.evidence import esc

VERDICT_CLASS = {"Y": "Y", "P": "P", "N": "N", "unknown": "U"}


def joined(words: Sequence[str]) -> str:
    """Words listed as a sentence lists them: "a", "a and b", "a, b and c"."""
    if len(words) < 2:
        return "".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


def musd(value: float) -> str:
    return f"${value:,.2f}M"


def percent(fraction: float) -> str:
    return f"{fraction * 100:.1f}%"


def served_percent(fraction: float, target: float) -> str:
    """A served fraction to one decimal, or more where one decimal would print a miss as the target itself, or
    a shortfall as full service."""
    digits = 1
    while digits < 4 and (
        _rounds_up_to(fraction, target, digits) or _rounds_up_to(fraction, 1.0, digits)
    ):
        digits += 1
    return f"{fraction * 100:.{digits}f}%"


def _rounds_up_to(fraction: float, level: float, digits: int) -> bool:
    """Whether a fraction below ``level`` prints as ``level`` itself at this many decimals of a percent."""
    return fraction < level and round(fraction * 100, digits) >= round(level * 100, digits)


def signed_percent(fraction: float) -> str:
    return f"{fraction * 100:+.1f}%"


def plain(value: float) -> str:
    """A number with thousands separators and no trailing zeros."""
    text = f"{value:,.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("", "-0") else text


def month_label(month: object) -> str:
    return pd.Timestamp(month).strftime("%b %Y")


def month_key(month: object) -> str:
    """The year and month as YYYY-MM, matching ``substr(CAST(month AS VARCHAR), 1, 7)`` in SQL."""
    return pd.Timestamp(month).strftime("%Y-%m")


def tag(verdict: str) -> str:
    return f'<span class="tag {VERDICT_CLASS[verdict]}">{esc(verdict)}</span>'


def analysis(sentence: str) -> str:
    """An interpretation: marked so a reader can tell it from a cited fact. It carries no claim."""
    return f'<p class="analysis"><strong>My analysis:</strong> {esc(sentence)}</p>'


def table(
    headers: list[str],
    rows: list[list[str]],
    *,
    numeric: frozenset[int] = frozenset(),
    centered: frozenset[int] = frozenset(),
) -> str:
    """A table whose cells are already-built HTML. ``numeric`` columns are right-aligned, ``centered`` centred."""

    def css_class(column: int) -> str:
        if column in numeric:
            return ' class="num"'
        return ' class="c"' if column in centered else ""

    head = "".join(f"<th{css_class(i)}>{esc(h)}</th>" for i, h in enumerate(headers))
    body = "\n".join(
        "<tr>" + "".join(f"<td{css_class(i)}>{cell}</td>" for i, cell in enumerate(row)) + "</tr>" for row in rows
    )
    return (
        f'<div class="table-wrap">\n<table>\n<thead><tr>{head}</tr></thead>\n'
        f"<tbody>\n{body}\n</tbody>\n</table>\n</div>"
    )
