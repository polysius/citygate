"""Show a PNG inline through the kitty graphics protocol, which Ghostty, kitty and WezTerm implement.

The image travels as base64 inside escape sequences ``ESC _ G <keys> ; <payload> ESC \\``. The first
chunk carries the keys (``a=T`` transmit and display, ``f=100`` PNG); every chunk but the last sets
``m=1`` to say more follows. The protocol caps one chunk's payload at 4096 bytes.
"""

from __future__ import annotations

import base64
import sys
from collections.abc import Mapping
from typing import TextIO

CHUNK_BYTES = 4096
GRAPHICS_TERM_PROGRAMS = {"ghostty", "kitty", "wezterm"}
GRAPHICS_TERMS = ("kitty", "ghostty")  # substrings of $TERM, for example xterm-kitty or xterm-ghostty

_START = "\x1b_G"
_END = "\x1b\\"


def supports_graphics(environ: Mapping[str, str]) -> bool:
    """Whether the terminal that started this process says it draws kitty-protocol images."""
    if environ.get("TERM_PROGRAM", "").lower() in GRAPHICS_TERM_PROGRAMS:
        return True
    term = environ.get("TERM", "").lower()
    if any(name in term for name in GRAPHICS_TERMS):
        return True
    return bool(environ.get("GHOSTTY_RESOURCES_DIR"))


def encode_png(png: bytes) -> str:
    """The escape sequences that draw ``png`` at the cursor."""
    payload = base64.b64encode(png).decode("ascii")
    chunks = [payload[start : start + CHUNK_BYTES] for start in range(0, len(payload), CHUNK_BYTES)] or [""]
    last = len(chunks) - 1
    sequences = []
    for index, chunk in enumerate(chunks):
        more = 0 if index == last else 1
        keys = f"a=T,f=100,m={more}" if index == 0 else f"m={more}"
        sequences.append(f"{_START}{keys};{chunk}{_END}")
    return "".join(sequences)


def show_png(png: bytes, out: TextIO | None = None) -> None:
    out = out or sys.stdout
    out.write(encode_png(png) + "\n")
    out.flush()
