import base64
import io

import pytest

from citygate.console import kitty

# The smallest PNG there is: 1 x 1 pixel.
TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="
)
TINY_B64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg=="


def test_a_small_png_is_one_chunk_with_the_full_keys():
    assert kitty.encode_png(TINY_PNG) == f"\x1b_Ga=T,f=100,m=0;{TINY_B64}\x1b\\"


def test_a_larger_png_is_split_into_4096_byte_chunks_and_only_the_last_says_m_0():
    png = bytes(range(256)) * 20  # 5120 bytes, 6828 base64 characters
    payload = base64.b64encode(png).decode()
    assert len(payload) == 6828
    expected = f"\x1b_Ga=T,f=100,m=1;{payload[:4096]}\x1b\\\x1b_Gm=0;{payload[4096:]}\x1b\\"
    assert kitty.encode_png(png) == expected


def test_a_payload_that_fills_chunks_exactly_has_no_empty_trailing_chunk():
    png = bytes(range(256)) * 24  # 6144 bytes, exactly 8192 base64 characters
    payload = base64.b64encode(png).decode()
    assert kitty.encode_png(png) == (f"\x1b_Ga=T,f=100,m=1;{payload[:4096]}\x1b\\\x1b_Gm=0;{payload[4096:]}\x1b\\")


def test_every_chunk_but_the_last_is_a_multiple_of_four_characters_and_none_exceeds_the_limit():
    png = bytes(range(256)) * 100
    chunks = [piece.split(";", 1)[1] for piece in kitty.encode_png(png).split("\x1b\\") if piece]
    assert all(len(chunk) <= 4096 for chunk in chunks)
    assert all(len(chunk) % 4 == 0 for chunk in chunks[:-1])
    assert base64.b64decode("".join(chunks)) == png


def test_show_png_writes_the_sequence_and_a_newline():
    out = io.StringIO()
    kitty.show_png(TINY_PNG, out)
    assert out.getvalue() == kitty.encode_png(TINY_PNG) + "\n"


@pytest.mark.parametrize(
    ("environ", "supported"),
    [
        ({"TERM_PROGRAM": "ghostty"}, True),
        ({"TERM_PROGRAM": "kitty"}, True),
        ({"TERM_PROGRAM": "WezTerm"}, True),
        ({"TERM": "xterm-kitty"}, True),
        ({"TERM": "xterm-ghostty"}, True),
        ({"GHOSTTY_RESOURCES_DIR": "C:/Ghostty/share"}, True),
        ({"TERM": "xterm-256color", "TERM_PROGRAM": "Apple_Terminal"}, False),
        ({"TERM_PROGRAM": "vscode"}, False),
        ({"GHOSTTY_RESOURCES_DIR": ""}, False),
        ({}, False),
    ],
)
def test_terminal_detection(environ, supported):
    assert kitty.supports_graphics(environ) is supported
