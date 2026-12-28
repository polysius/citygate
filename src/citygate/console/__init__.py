"""The operator's front ends after a run: a Textual console, inline terminal charts and the data they read.

Only ``app`` imports Textual; ``data``, ``charts`` and ``kitty`` stay plain so tests and the HTTP API in
``citygate.serve`` can share them.
"""
