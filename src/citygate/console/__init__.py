"""The operator's front ends after a run: a Textual console, inline terminal charts and the data they read.

Nothing here imports Textual or FastAPI except ``app`` and ``serve``; ``data``, ``charts`` and
``kitty`` stay plain so tests and the HTTP API can share them.
"""
