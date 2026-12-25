"""Read a filing's paginated HTML into the headings, paragraphs and tables a citation can point at.

The filings are the ones synth.py writes: a flat body of headings, paragraphs and tables, with an
``<hr>`` between pages. A heading that starts "Item N." opens a section.
"""

import re
from dataclasses import dataclass, field

from bs4 import BeautifulSoup

SECTION_HEADING_RE = re.compile(r"^item\s+\d+\.", re.IGNORECASE)


@dataclass
class Block:
    kind: str  # "heading", "text" or "table"
    page: int  # counted from 1
    section: str | None  # the "Item N." heading this block is under
    text: str = ""
    rows: list[list[str]] = field(default_factory=list)  # only for tables


def parse_filing(content: bytes) -> list[Block]:
    body = BeautifulSoup(content.decode("utf-8"), "lxml").body
    blocks: list[Block] = []
    page = 1
    section = None
    for element in body.find_all(["h1", "h2", "p", "table", "hr"], recursive=False):
        if element.name == "hr":
            page += 1
        elif element.name == "table":
            rows = [
                [_text(cell) for cell in row.find_all(["th", "td"])]
                for row in element.find_all("tr")
            ]
            blocks.append(Block("table", page, section, rows=rows))
        else:
            text = _text(element)
            if SECTION_HEADING_RE.match(text):
                section = text
            kind = "text" if element.name == "p" else "heading"
            blocks.append(Block(kind, page, section, text=text))
    return blocks


def _text(element) -> str:
    return " ".join(element.get_text().split())
