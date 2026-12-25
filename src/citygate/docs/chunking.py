"""Split parsed filings into chunks for retrieval.

A chunk never crosses an Item or Part boundary, and each table is kept in chunks of its own. A
chunk remembers the pages it spans, so an answer built from it can cite a page.
"""

from dataclasses import dataclass

from citygate.docs.parser import Block

TARGET_CHARACTERS = 1_500
CELL_SEPARATOR = " | "  # between the cells of a table row in a chunk's text


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document: str  # filing name, for example "gas-supply-plan"
    section: str | None
    first_page: int
    last_page: int
    text: str


@dataclass
class Piece:
    """A block, or a part of an oversized block, ready to be packed into a chunk."""

    text: str
    page: int
    section: str | None
    is_table: bool


def table_to_text(block: Block) -> str:
    """Join cells with the separator and keep empty cells, so values stay under their headers."""
    return "\n".join(CELL_SEPARATOR.join(row).rstrip(" |") for row in block.rows)


def chunk_by_section(
    document: str, blocks: list[Block], target: int = TARGET_CHARACTERS
) -> list[Chunk]:
    return _pack(document, _pieces(blocks, target), target)


def _starts_new_chunk(previous: Piece, piece: Piece) -> bool:
    """A new section starts a new chunk, and a table is never joined to the text next to it."""
    return piece.section != previous.section or piece.is_table or previous.is_table


def _pieces(blocks: list[Block], target: int) -> list[Piece]:
    pieces = []
    for block in blocks:
        text = (table_to_text(block) if block.kind == "table" else block.text).strip()
        for part in _split(text, target):
            pieces.append(Piece(part, block.page, block.section, block.kind == "table"))
    return pieces


def _split(text: str, target: int) -> list[str]:
    """Cut text longer than `target` at a line break, else a space, so words stay whole.

    A line break comes first so that a long table is cut between rows and not inside one.
    """
    parts = []
    while len(text) > target:
        window = text[:target]
        cut = window.rfind("\n")
        if cut <= 0:
            cut = window.rfind(" ")
        if cut <= 0:
            cut = target
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    return [*parts, text] if text else parts


def _pack(document: str, pieces: list[Piece], target: int) -> list[Chunk]:
    groups: list[list[Piece]] = []
    size = 0
    for piece in pieces:
        too_big = size + len(piece.text) > target
        if not groups or too_big or _starts_new_chunk(groups[-1][-1], piece):
            groups.append([])
            size = 0
        groups[-1].append(piece)
        size += len(piece.text) + 1  # the joining newline

    return [
        Chunk(
            chunk_id=f"{document}#{number}",
            document=document,
            section=group[0].section,
            first_page=group[0].page,
            last_page=group[-1].page,
            text="\n".join(piece.text for piece in group),
        )
        for number, group in enumerate(groups)
    ]
