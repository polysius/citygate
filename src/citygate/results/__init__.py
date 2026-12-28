"""Write RESULTS.md from runs of the decision cycle, so that no number in it is copied by hand.

``write_results`` runs the baseline and the what-if runs in a fresh data folder, reads each run's
tables back from the warehouse, and renders them. The rendering is pure functions over DataFrames:
the fixed prose is in ``TEMPLATE``, and every sentence whose truth depends on the data is built
from the data.
"""

from citygate.results.page import render_results
from citygate.results.run import ResultsError, read_run, write_results
from citygate.results.what_ifs import what_moved

__all__ = ["ResultsError", "read_run", "render_results", "what_moved", "write_results"]
