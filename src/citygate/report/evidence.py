"""Claims, and the evidence appendix that backs each one.

A claim is a fact in the brief with a number or name that a reader can check. Its marker in the text is a
link to an appendix entry holding the source and, when a table carries the value, a SQL query over the
warehouse's ``art_*`` tables, filtered by run and artifact, that reproduces it.

``artifact`` claims read one stored value of one artifact. ``sql`` claims aggregate rows of an artifact
(a sum, a count, a minimum) or read the run's own record. ``document`` claims rest on a page of a filed
document, and their SQL reads the value as the extraction stored it.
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
    """One artifact inside one run: builds the SQL that reproduces a number from its art_* tables."""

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


@dataclass(frozen=True)
class Claim:
    claim_id: str
    text: str
    value: float | str
    source_kind: str
    source_ref: str
    sql: str | None
    verdict: str
    label: str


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
        sql: str | None,
        label: str,
        verdict: str = "",
    ) -> str:
        """``shown`` in bold followed by a bracketed link to the claim's appendix entry."""
        key = (ref, sql if sql is not None else text, verdict)
        claim = self._by_key.get(key)
        if claim is None:
            stored = value if isinstance(value, str) else float(value)
            claim = Claim(f"c{len(self._claims) + 1}", text, stored, kind, ref, sql, verdict, label)
            self._claims.append(claim)
            self._by_key[key] = claim
        return f'<b>{esc(shown)}</b> <a class="src" href="#{claim.claim_id}">{esc(claim.label)}</a>'

    def cite_artifact(
        self, scope: Scope, shown: str, *, text: str, value: float | str, sql: str | None,
        kind: str = ARTIFACT, verdict: str = "",
    ) -> str:
        return self.cite(
            shown, text=text, value=value, kind=kind, ref=scope.ref, sql=sql,
            label=scope.artifact.KIND, verdict=verdict,
        )

    @property
    def claims(self) -> tuple[Claim, ...]:
        return tuple(self._claims)

    def frame(self) -> pd.DataFrame:
        rows = [
            {
                "claim_id": c.claim_id, "text": c.text, "verdict": c.verdict,
                "source_kind": c.source_kind, "source_ref": c.source_ref,
                "sql": c.sql, "expected_value": _as_text(c.value),
            }
            for c in self._claims
        ]
        return pd.DataFrame(rows, columns=[*Brief.COLUMNS, "sql", "expected_value"])


def _as_text(value: float | str) -> str:
    """One column holds names and numbers alike; ``repr`` keeps every digit of a float."""
    return value if isinstance(value, str) else repr(value)


def render_appendix(claims: tuple[Claim, ...]) -> str:
    """One anchored entry per claim: where it came from and how to reproduce it."""
    entries = "\n".join(_appendix_entry(c) for c in claims)
    return (
        '<h2 id="evidence">Evidence appendix</h2>\n'
        "<p>Each entry gives the source of one claim. Run the query against the run's warehouse to get the "
        "claimed value back as the column <code>value</code>.</p>\n"
        f'<ol class="evidence">\n{entries}\n</ol>'
    )


def _appendix_entry(claim: Claim) -> str:
    if claim.sql is None:
        query = (
            '<p class="nosql">No table holds this value. It is a field of the artifact object itself, '
            "so the query cannot reproduce it.</p>"
        )
    else:
        query = f'<pre class="sql"><code>{esc(claim.sql)}</code></pre>'
    return (
        f'<li id="{claim.claim_id}" data-value="{esc(claim.value)}">\n'
        f"<p>{esc(claim.text)}</p>\n"
        f'<div class="meta"><div>Source kind: <b>{esc(claim.source_kind)}</b></div>'
        f"<div>Source: <b>{esc(claim.source_ref)}</b></div></div>\n"
        f"{query}\n</li>"
    )
