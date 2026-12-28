"""Claims, and the evidence appendix that backs each one.

A claim is a fact in the brief with a number or name that a reader can check. Its marker in the text is a
link to an appendix entry holding the source and a SQL query over the warehouse, filtered by run and artifact.

A query either computes the claimed value from lower-level rows (a sum, a count, a rule applied to a
backtest) or rests on a value the run stored: it reads it, or works the claim out from it. Only the first
checks the figure; the second traces it. Each claim records which of the two it is, and the brief says so.
``sql`` claims compute or read the run's own record, ``artifact`` claims rest on a stored value, and
``document`` claims rest on a page of a filed document, with a query that reads the value as the extraction
stored it.
"""

from __future__ import annotations

import html
from dataclasses import dataclass

import pandas as pd

from citygate.core.contracts import Artifact, Brief

ARTIFACT, DOCUMENT, SQL = "artifact", "document", "sql"


def esc(value: object) -> str:
    """Escape anything that comes from data before it goes into the page."""
    return html.escape(str(value), quote=True)


def sql_literal(value: object) -> str:
    return "'" + str(value).replace("'", "''") + "'"


@dataclass(frozen=True)
class Scope:
    """One artifact inside one run: builds SQL over its art_* tables."""

    run_id: str
    artifact: Artifact

    @property
    def predicate(self) -> str:
        return f"run_id = {sql_literal(self.run_id)} AND artifact_id = {sql_literal(self.artifact.id)}"

    @property
    def ref(self) -> str:
        return f"{self.artifact.KIND}:{self.artifact.id}"

    def rows(self, select_list: str, table: str, *conditions: str) -> str:
        where = "\n  AND ".join((self.predicate, *conditions))
        return f"SELECT {select_list}\nFROM {table}\nWHERE {where}"

    def select(self, expression: str, table: str, *conditions: str) -> str:
        """A query whose single column ``value`` holds the number a claim states."""
        return self.rows(f"{expression} AS value", table, *conditions)


def run_select(run_id: str, expression: str, table: str, *conditions: str) -> str:
    """Like ``Scope.select`` for a run known only by its id, such as an earlier one."""
    where = "\n  AND ".join((f"run_id = {sql_literal(run_id)}", *conditions))
    return f"SELECT {expression} AS value\nFROM {table}\nWHERE {where}"


def change_select(previous_run_id: str, run_id: str, expression: str, table: str, *conditions: str) -> str:
    """A query for how much a figure moved between two runs: the later run's figure less the earlier one's."""
    later, earlier = (run_select(r, expression, table, *conditions) for r in (run_id, previous_run_id))
    return f"SELECT (\n{later}\n) - (\n{earlier}\n) AS value"


@dataclass(frozen=True)
class Claim:
    claim_id: str
    text: str
    value: float | str
    source_kind: str
    source_ref: str
    sql: str
    recomputes: bool
    verdict: str
    label: str

    @property
    def method(self) -> str:
        return "recomputes" if self.recomputes else "reads"


class ClaimBook:
    """Collects claims in order of first mention and hands back the marked-up text for each."""

    def __init__(self) -> None:
        self._claims: list[Claim] = []
        self._by_key: dict[tuple[str, str, str], Claim] = {}

    def cite(
        self,
        shown: str,
        *,
        text: str,
        value: float | str,
        kind: str,
        ref: str,
        sql: str,
        label: str,
        recomputes: bool = False,
        verdict: str = "",
    ) -> str:
        """``shown`` in bold followed by a bracketed link to the claim's appendix entry."""
        key = (ref, sql, verdict)
        claim = self._by_key.get(key)
        if claim is None:
            stored = value if isinstance(value, str) else float(value)
            claim = Claim(
                f"c{len(self._claims) + 1}", text, stored, kind, ref, sql, recomputes, verdict, label,
            )
            self._claims.append(claim)
            self._by_key[key] = claim
        # The number is the entry's position in the appendix. No space, so it stays on the figure's line.
        number = claim.claim_id.removeprefix("c")
        # A one-word figure such as an asset id stays whole; a longer list of words may wrap.
        unbroken = "" if " " in shown else ' class="nowrap"'
        return (
            f'<b{unbroken}>{esc(shown)}</b><a class="src" href="#{claim.claim_id}" '
            f'aria-label="Source {number}: {esc(claim.label)}">{number}</a>'
        )

    def cite_artifact(
        self, scope: Scope, shown: str, *, text: str, value: float | str, sql: str,
        recomputes: bool = False, verdict: str = "",
    ) -> str:
        return self.cite(
            shown, text=text, value=value, kind=SQL if recomputes else ARTIFACT, ref=scope.ref, sql=sql,
            label=scope.artifact.KIND, recomputes=recomputes, verdict=verdict,
        )

    @property
    def claims(self) -> tuple[Claim, ...]:
        return tuple(self._claims)

    def frame(self) -> pd.DataFrame:
        rows = [
            {
                "claim_id": c.claim_id, "text": c.text, "verdict": c.verdict,
                "source_kind": c.source_kind, "source_ref": c.source_ref,
                "sql": c.sql, "expected_value": _as_text(c.value), "method": c.method,
            }
            for c in self._claims
        ]
        return pd.DataFrame(rows, columns=[*Brief.COLUMNS, "sql", "expected_value", "method"])


def _as_text(value: float | str) -> str:
    """One column holds names and numbers alike; ``repr`` keeps every digit of a float."""
    return value if isinstance(value, str) else repr(value)


def method_summary(claims: tuple[Claim, ...]) -> str:
    """How much of the brief its own queries check, for the reader."""
    recomputed = sum(c.recomputes for c in claims)
    return (
        f"{recomputed} of the {len(claims)} claims are computed by their query from lower-level rows. "
        f"The other {len(claims) - recomputed} rest on a figure the run stored, which the query does not re-derive."
    )


def render_appendix(claims: tuple[Claim, ...]) -> str:
    """One anchored entry per claim: where it came from and the query behind it."""
    entries = "\n".join(_appendix_entry(c) for c in claims)
    return (
        '<h2 id="evidence">Evidence appendix</h2>\n'
        "<p>The numbers in brackets in the text point to these entries. Each gives the source of one claim and, "
        "behind \"Show the query\", the SQL to run against the run's warehouse (its database) to get the claimed "
        "value as the column <code>value</code>. The source kind is <b>document</b> for a page of a filed "
        "document, <b>artifact</b> for a result the run stored, and <b>sql</b> for a query over stored rows or "
        "the run's own record.</p>\n"
        f'<ol class="evidence">\n{entries}\n</ol>'
    )


METHOD_NOTES = {
    "recomputes": "This query computes the figure from rows in the warehouse.",
    "reads": (
        "This query reads the figure as the run stored it, or works it out from a stored figure. "
        "It does not recompute it from lower-level rows."
    ),
}


def _appendix_entry(claim: Claim) -> str:
    return (
        f'<li id="{claim.claim_id}" data-value="{esc(claim.value)}">\n'
        f"<p>{esc(claim.text)}</p>\n"
        f'<div class="meta"><div>Source kind: <b>{esc(claim.source_kind)}</b></div>'
        f"<div>Source: <b>{esc(claim.source_ref)}</b></div></div>\n"
        f"<details><summary>Show the query</summary>\n"
        f"<p>{METHOD_NOTES[claim.method]}</p>\n"
        f'<pre class="sql"><code>{esc(claim.sql)}</code></pre>\n</details>\n</li>'
    )
