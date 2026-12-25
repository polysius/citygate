from citygate.docs.parser import Block, parse_filing

FILING = b"""<!DOCTYPE html>
<html><head><title>Plan</title></head>
<body>
<h1>Gas Supply Plan</h1>
<p>Filed   with the
Department.</p>
<hr style="page-break-after:always"/>
<h2>Item 1. Contracted resources</h2>
<table>
<tr><th>Term</th><th>Value</th></tr>
<tr><td>Pipeline &amp; storage</td><td>32,500</td></tr>
</table>
</body></html>
"""


def test_blocks_carry_their_page_and_section():
    section = "Item 1. Contracted resources"

    assert parse_filing(FILING) == [
        Block("heading", 1, None, text="Gas Supply Plan"),
        Block("text", 1, None, text="Filed with the Department."),
        Block("heading", 2, section, text=section),
        Block("table", 2, section, rows=[["Term", "Value"], ["Pipeline & storage", "32,500"]]),
    ]
