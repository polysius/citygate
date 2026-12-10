"""The brief's stylesheet: light and dark themes from CSS variables, no script.

The page follows the reader's colour scheme. Setting ``data-theme="light"`` or ``"dark"`` on the root
element overrides it.
"""

from __future__ import annotations

_LIGHT = """--bg: #f6f7f4; --surface: #ffffff; --ink: #1c1f1d; --muted: #596058; --line: #dfe3dc;
  --accent: #1b5e7b; --yes: #1c6a36; --yes-bg: #e1f1e6; --part: #77590a; --part-bg: #faf0d0;
  --no: #8b2b2b; --no-bg: #f7e2e0; --unk: #474b69; --unk-bg: #e8e9f2; --note-bg: #ecf3f7;"""

_DARK = """--bg: #151716; --surface: #1e211f; --ink: #e9ebe7; --muted: #a5aaa2; --line: #333733;
  --accent: #7fb9d6; --yes: #8cd4a3; --yes-bg: #1b3225; --part: #eecb6a; --part-bg: #392f15;
  --no: #efa29a; --no-bg: #3a201e; --unk: #bfc2e4; --unk-bg: #292b3b; --note-bg: #1b2831;"""

CSS = f"""
:root {{
  {_LIGHT}
}}
@media (prefers-color-scheme: dark) {{
  :root:not([data-theme="light"]) {{
  {_DARK}
  }}
}}
:root[data-theme="dark"] {{
  {_DARK}
}}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--bg); color: var(--ink);
  font: 16px/1.6 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }}
main {{ max-width: 980px; margin: 0 auto; padding: 32px 16px 80px; }}
h1 {{ font-size: 1.9rem; line-height: 1.25; margin: 0 0 8px; }}
h2 {{ font-size: 1.35rem; margin: 48px 0 12px; padding-top: 8px; border-top: 1px solid var(--line); }}
h3 {{ font-size: 1.15rem; margin: 0 0 4px; }}
h4 {{ font-size: .95rem; margin: 14px 0 4px; color: var(--muted); }}
p, li {{ max-width: 76ch; }}
a {{ color: var(--accent); }}
a.src {{ font-size: .8em; text-decoration: none; white-space: nowrap; }}
a.src::before {{ content: "["; }} a.src::after {{ content: "]"; }}
.lede {{ color: var(--muted); margin: 0 0 24px; }}
.card {{ background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 20px;
  margin: 16px 0; }}
.note {{ background: var(--note-bg); border-radius: 10px; padding: 16px 20px; margin: 16px 0; }}
.analysis {{ color: var(--muted); }}
.meta {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 6px 16px;
  font-size: .9rem; color: var(--muted); margin: 8px 0 4px; }}
.meta b {{ color: var(--ink); font-weight: 600; }}
.verdict {{ margin-top: 14px; padding: 12px 14px; border-radius: 8px; background: var(--bg);
  border: 1px solid var(--line); }}
.tag {{ display: inline-block; font-size: .75rem; font-weight: 600; padding: 1px 8px; border-radius: 999px;
  margin-left: 6px; vertical-align: middle; }}
.Y {{ color: var(--yes); background: var(--yes-bg); }}
.P {{ color: var(--part); background: var(--part-bg); }}
.N {{ color: var(--no); background: var(--no-bg); }}
.U {{ color: var(--unk); background: var(--unk-bg); }}
.table-wrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; background: var(--surface);
  margin: 12px 0; }}
table {{ border-collapse: collapse; width: 100%; font-size: .88rem; }}
th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
th {{ background: var(--bg); font-weight: 600; }}
td.c, th.c {{ text-align: center; }}
td.c span.tag {{ min-width: 54px; margin: 0 0 4px; }}
td.num, th.num {{ text-align: right; white-space: nowrap; }}
ul, ol {{ padding-left: 22px; }} li {{ margin: 4px 0; }}
.toc {{ columns: 2 240px; font-size: .92rem; }}
.toc a {{ text-decoration: none; }}
ol.evidence > li {{ border-bottom: 1px solid var(--line); padding-bottom: 8px; }}
ol.evidence p {{ margin: 0 0 4px; }}
pre.sql {{ overflow-x: auto; background: var(--surface); border: 1px solid var(--line); border-radius: 8px;
  padding: 10px 12px; font-size: .82rem; margin: 6px 0 0; }}
li:target {{ background: var(--note-bg); }}
footer {{ margin-top: 48px; font-size: .85rem; color: var(--muted); }}
"""
