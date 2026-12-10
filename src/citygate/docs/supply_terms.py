"""Read the contracted supply terms back out of the filed gas supply plan.

The plan states its terms in a table under "Contracted resources". Each row is a label, a value
and a unit. The reader maps the label to a ``SupplyTerms`` key and cites the page the row is on.
"""

from __future__ import annotations

import re

import pandas as pd

from citygate.core.contracts import Citation, SupplyTerms
from citygate.docs.terms import FILED_TERM_WORDING, RESOURCES_SECTION, SUPPLY_PLAN_DOC_ID

CELL_SEPARATOR = " | "  # how chunking.table_to_text joins the cells of a table row
NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")

# Units that change the number. Every other unit is descriptive: the value already is in the
# unit SupplyTerms uses.
UNIT_SCALE = {"%": 0.01, "percent": 0.01, "bcf": 1_000.0}


class SupplyTermsError(ValueError):
    """A supply term is missing from the filing or its value cannot be read."""


def _normalize(label: str) -> str:
    return " ".join(label.lower().split())


TERM_BY_LABEL = {_normalize(label): term for term, (label, _) in FILED_TERM_WORDING.items()}


def parse_value(term: str, cell: str, unit: str) -> float:
    """A number as filed ("32,500", "$0.15", "30%") in the unit SupplyTerms uses."""
    number = cell.replace(",", "").replace("$", "").replace("%", "").strip()
    if not NUMBER_RE.fullmatch(number):
        raise SupplyTermsError(f"supply term {term!r} has unparseable value {cell!r}")
    scale = UNIT_SCALE.get(unit.strip().lower(), 1.0)
    if "%" in cell:
        scale = UNIT_SCALE["%"]
    return float(number) * scale


def read_supply_terms(chunks: pd.DataFrame) -> SupplyTerms:
    """Parse the contracted resources table of the gas supply plan in a DocIndex's chunks."""
    plan = chunks[chunks["doc_id"] == SUPPLY_PLAN_DOC_ID]
    in_section = plan["section"].fillna("").str.contains(RESOURCES_SECTION, case=False)

    values: dict[str, float] = {}
    citations: dict[str, Citation] = {}
    for chunk in plan[in_section].itertuples():
        for line in chunk.text.splitlines():
            cells = [cell.strip() for cell in line.split(CELL_SEPARATOR)]
            term = TERM_BY_LABEL.get(_normalize(cells[0]))
            if term is None:
                continue
            if term in values:
                raise SupplyTermsError(f"supply term {term!r} is filed twice")
            unit = cells[2] if len(cells) > 2 else ""
            values[term] = parse_value(term, cells[1] if len(cells) > 1 else "", unit)
            citations[term] = Citation(SUPPLY_PLAN_DOC_ID, int(chunk.first_page), str(chunk.section))

    missing = [term for term in SupplyTerms.TERM_NAMES if term not in values]
    if missing:
        raise SupplyTermsError(
            f"supply terms missing from the {SUPPLY_PLAN_DOC_ID!r} table {RESOURCES_SECTION!r}: {missing}"
        )
    return SupplyTerms(values=values, citations=citations)
