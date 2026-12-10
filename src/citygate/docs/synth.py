"""Four synthetic filings of the utility, written as paginated HTML the parser reads.

Pages are separated by ``page-break-after`` rules, as in the EDGAR filings the parser was built
on. Section headings are written "Item N. Title" because the parser tracks those as sections.

The gas supply plan carries the contracted supply terms in one table on a page of its own. Its
values come from ``FILED_SUPPLY_TERMS`` unless the caller passes different ones, which lets tests
file a different pipeline capacity and watch the optimiser's inputs change.
"""

from __future__ import annotations

import html
from collections.abc import Iterable, Mapping
from pathlib import Path

import pandas as pd

from citygate.core.catalog import SOURCES_BY_NAME
from citygate.core.contracts import DEFECT_CLASSES, SupplyTerms
from citygate.core.settings import Settings
from citygate.docs.terms import FILED_TERM_WORDING, SUPPLY_PLAN_DOC_ID
from citygate.world.fleet import FILED_SUPPLY_TERMS

PAGE_BREAK = '<hr style="page-break-after:always"/>'

# Days within which the standard requires a repair of each defect class.
REPAIR_INTERVAL_DAYS: dict[str, int] = {
    "clean": 0, "coating_loss": 3, "pitting": 7, "corrosion": 14, "hotspot": 10, "crack": 30,
}


# --- HTML building blocks ----------------------------------------------------------------------


def _p(text: str) -> str:
    return f"<p>{html.escape(text)}</p>"


def _h1(text: str) -> str:
    return f"<h1>{html.escape(text)}</h1>"


def _item(number: int, title: str) -> str:
    return f"<h2>Item {number}. {html.escape(title)}</h2>"


def _table(header: list[str], rows: Iterable[list[str]]) -> str:
    def row_html(cells: list[str], tag: str) -> str:
        return "<tr>" + "".join(f"<{tag}>{html.escape(c)}</{tag}>" for c in cells) + "</tr>"

    body = [row_html(header, "th"), *(row_html(r, "td") for r in rows)]
    return "<table>\n" + "\n".join(body) + "\n</table>"


def _document(title: str, pages: list[list[str]]) -> str:
    body = f"\n{PAGE_BREAK}\n".join("\n".join(page) for page in pages)
    return (
        f'<!DOCTYPE html>\n<html><head><meta charset="utf-8"/><title>{html.escape(title)}</title></head>\n'
        f"<body>\n{body}\n</body></html>\n"
    )


def format_term_value(value: float) -> str:
    """A value the way a filing prints it: thousands separators and no trailing zeros."""
    return f"{value:,.4f}".rstrip("0").rstrip(".")


# --- The four filings --------------------------------------------------------------------------


def gas_supply_plan(terms: Mapping[str, float]) -> str:
    resource_rows = [
        [label, format_term_value(terms[name]), unit] for name, (label, unit) in FILED_TERM_WORDING.items()
    ]
    return _document("Gas Supply Plan, gas year 2026/27", [
        [
            _h1("Gas Supply Plan, gas year 2026/27"),
            _p("Filed with the Department of Public Utilities by the Company for the gas year "
               "November 1, 2026 through October 31, 2027."),
        ],
        [
            _item(1, "Overview"),
            _p("This plan sets out how the Company will meet firm sendout during gas year 2026/27 at the "
               "lowest expected cost while keeping every firm customer served on the design day. Supply "
               "comes from firm pipeline transportation, underground storage and liquefied natural gas "
               "peaking plants on the coast."),
            _p("The plan is built from a forecast of monthly demand under each historical weather year, "
               "and it fixes monthly pipeline nominations before the weather is known. Peaking supply and "
               "storage withdrawals are then dispatched once the weather is known."),
        ],
        [
            _item(2, "Demand forecast method"),
            _p("Monthly residential and commercial demand is forecast from heating degree days at Boston "
               "Logan and from customer counts. Each of the historical weather years is applied to the "
               "plan year to give one demand scenario per weather year."),
            _p("Forecast accuracy is checked by a rolling backtest against seasonal naive forecasts. "
               "Prediction intervals come from split conformal calibration, so an eighty percent interval "
               "covers about eighty percent of held out days."),
        ],
        [
            _item(3, "Contracted resources"),
            _p("The table below lists the supply contracts and price terms the Company has filed for the "
               "plan year. The plan optimiser uses these values and no others."),
            _table(["Term", "Value", "Unit"], resource_rows),
        ],
        [
            _item(4, "Risk factors"),
            _p("Cold snaps are the main risk. A run of days well below the design temperature drains "
               "storage faster than it can be refilled and raises the price of peaking gas."),
            _p("Pipeline compressor outages reduce the gas the pipeline can deliver. Each compressor "
               "station is driven by four turbine units, and the loss of a unit removes an equal share of "
               "the contracted pipeline capacity until it is repaired."),
        ],
        [
            _item(5, "Storm resilience"),
            _p("Two LNG plants supply peaking gas. The estuary LNG plant (LNG-A) sits on low ground near "
               "the coast and floods first in a storm surge, so the plan treats its capacity as at risk in "
               "any month with a coastal storm."),
            _p("The harbor LNG plant (LNG-B) stands on higher ground. Inspection and maintenance follow "
               "the Company's inspection standard, and flood depth at each site comes from a shallow water "
               "model of the coast."),
        ],
    ])


def rate_case() -> str:
    return _document("Rate Case Excerpt, test year 2025", [
        [
            _h1("Rate Case Excerpt, test year 2025"),
            _p("Petition of the Company for an increase in base distribution rates."),
        ],
        [
            _item(1, "Revenue requirement"),
            _p("The Company requests a revenue requirement of $412.8 million for the test year, which is "
               "$38.6 million above the revenue at current rates. The increase recovers the cost of pipe "
               "replacement and a higher return on a larger rate base."),
            _p("The rate base is $1,962.4 million. The requested return on equity is 9.7 percent on an "
               "equity ratio of 52 percent."),
        ],
        [
            _item(2, "Customer classes"),
            _p("Customers are grouped into four classes by how they use gas. Residential heating "
               "customers are the largest class and drive the winter peak."),
            _table(
                ["Customer class", "Customers", "Deliveries (MMcf)", "Share of revenue"],
                [
                    ["Residential non-heating", "88,400", "3,150", "6.1%"],
                    ["Residential heating", "612,900", "58,700", "58.3%"],
                    ["Small commercial", "54,300", "14,200", "17.6%"],
                    ["Large commercial and industrial", "9,800", "21,900", "18.0%"],
                ],
            ),
        ],
        [
            _item(3, "Proposed tariff"),
            _p("The proposed tariff keeps a monthly customer charge for each class and a delivery charge "
               "per therm. The customer charge for residential heating rises by $2.50 a month."),
            _table(
                ["Rate schedule", "Customer charge ($/month)", "Delivery charge ($/therm)"],
                [
                    ["R-1 Residential non-heating", "12.50", "0.9120"],
                    ["R-3 Residential heating", "14.75", "0.7840"],
                    ["G-41 Small commercial", "38.00", "0.6310"],
                    ["G-42 Large commercial and industrial", "215.00", "0.3980"],
                ],
            ),
        ],
    ])


_DEFECT_PROSE: dict[str, str] = {
    "clean": "A clean surface shows bare, uniform metal or intact coating with no discoloration.",
    "coating_loss": "Coating loss is flaking, blistering or missing paint that leaves the wall exposed to "
                    "moisture.",
    "pitting": "Pitting is small, deep craters in the metal surface, often in clusters, where localized "
               "corrosion has started to eat into the wall.",
    "corrosion": "Corrosion is broad rust or scale across the wall that thins the pipe over an area.",
    "hotspot": "A hotspot is a patch of abnormal heat or discoloration on a pipe, valve or compressor "
               "casing that points to a leak, a failing seal or friction.",
    "crack": "A crack is a thin, sharp line in the pipe wall or a weld, which can grow under pressure "
             "cycling and release gas.",
}


def _defect_paragraph(defect_class: str) -> str:
    days = REPAIR_INTERVAL_DAYS[defect_class]
    name = defect_class.replace("_", " ").capitalize()
    if days == 0:
        action = "No repair is needed, so the repair interval is 0 days."
    else:
        action = f"A finding of {defect_class.replace('_', ' ')} must be repaired within {days} days."
    return _p(f"{name}. {_DEFECT_PROSE[defect_class]} {action}")


def inspection_standard() -> str:
    paragraphs = [_defect_paragraph(c) for c in DEFECT_CLASSES]
    half = len(paragraphs) // 2
    return _document("Inspection and Maintenance Standard", [
        [
            _h1("Inspection and Maintenance Standard"),
            _p("Standard for the visual inspection of gas pipe, compressor stations and LNG plants."),
        ],
        [
            _item(1, "Scope"),
            _p("This standard applies to every compressor turbine unit, pipe segment, valve station and "
               "LNG peaking plant. Each asset is photographed during a scheduled inspection and the "
               "photographs are classified by the defect they show."),
        ],
        [_item(2, "Defect classes and repair intervals"), *paragraphs[:half]],
        paragraphs[half:],
        [
            _item(3, "Records"),
            _p("Every inspection is recorded with the asset identifier, the date and the defect class. "
               "The repair interval counts from the inspection date, and an overdue repair is reported to "
               "the operations manager."),
        ],
    ])


def efficiency_programs() -> str:
    return _document("Annual Report on Energy Efficiency Programs, 2025", [
        [
            _h1("Annual Report on Energy Efficiency Programs, 2025"),
            _p("Report of the Company on its customer energy efficiency programs for program year 2025."),
        ],
        [
            _item(1, "Program overview"),
            _p("The Company spent $61.4 million on efficiency programs in 2025 and enrolled 142,000 "
               "customers. Verified savings were 9.8 million therms for the year."),
        ],
        [
            _item(2, "Program categories"),
            _p("Five categories of offers are available. Rebates reduce the price of a high efficiency "
               "furnace or boiler. Home energy audits identify the measures that suit a house. Smart "
               "thermostats cut the heating load by lowering the setpoint when no one is home. Insulation "
               "and air sealing reduce heat loss through the building shell. Heat pump conversions replace "
               "a gas heating system with an electric one."),
            _table(
                ["Category", "Participants", "Verified savings (therms)", "Spend ($ million)"],
                [
                    ["Equipment rebates", "31,200", "2,350,000", "14.2"],
                    ["Home energy audits", "58,400", "1,120,000", "9.6"],
                    ["Smart thermostats", "27,900", "1,640,000", "6.1"],
                    ["Insulation and air sealing", "18,300", "3,310,000", "24.9"],
                    ["Heat pump conversions", "6,200", "1,380,000", "6.6"],
                ],
            ),
        ],
        [
            _item(3, "How savings are measured"),
            _p("Savings are measured in three steps. First, each installed measure earns a deemed saving "
               "from a technical reference manual. Second, an independent evaluator compares billing data "
               "before and after the installation, normalized to a typical weather year by heating degree "
               "days, to find the realization rate."),
            _p("Third, the net to gross ratio removes savings that would have happened without the "
               "program, such as customers who would have bought the same equipment anyway. Reported "
               "savings are the deemed savings times the realization rate times the net to gross ratio."),
        ],
    ])


# --- Writing the files -------------------------------------------------------------------------

DOCS_DIR = "synthetic/docs"


def _filings(terms: Mapping[str, float]) -> list[tuple[str, str, str, str]]:
    """(doc_id, title, kind, html) of each filing."""
    return [
        (SUPPLY_PLAN_DOC_ID, "Gas Supply Plan, gas year 2026/27", "supply_plan", gas_supply_plan(terms)),
        ("rate-case", "Rate Case Excerpt, test year 2025", "rate_case", rate_case()),
        ("inspection-standard", "Inspection and Maintenance Standard", "standard", inspection_standard()),
        ("efficiency-programs", "Annual Report on Energy Efficiency Programs, 2025", "report",
         efficiency_programs()),
    ]


def generate(settings: Settings, supply_terms: Mapping[str, float] | None = None) -> list[Path]:
    """Write the four filings and the documents table. ``supply_terms`` overrides filed values by name."""
    overrides = dict(supply_terms or {})
    unknown = sorted(set(overrides) - set(SupplyTerms.TERM_NAMES))
    if unknown:
        raise ValueError(f"unknown supply terms {unknown}")
    terms = {**FILED_SUPPLY_TERMS, **overrides}

    written, rows = [], []
    for doc_id, title, kind, content in _filings(terms):
        relative = f"{DOCS_DIR}/files/{doc_id}.html"
        path = settings.resolve(relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content.encode("utf-8"))
        written.append(path)
        rows.append({"doc_id": doc_id, "title": title, "kind": kind, "path": relative})

    table_path = settings.resolve(SOURCES_BY_NAME["documents"].path)
    columns = list(SOURCES_BY_NAME["documents"].columns)
    pd.DataFrame(rows, columns=columns).to_csv(table_path, index=False, lineterminator="\n")
    return [table_path, *written]
