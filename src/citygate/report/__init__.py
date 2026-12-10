"""The decision brief: a self-contained HTML page in which every claim links to its evidence."""

from citygate.report.inputs import BriefArtifacts, BriefContext, default_source_provenance
from citygate.report.page import render_brief

__all__ = ["BriefArtifacts", "BriefContext", "default_source_provenance", "render_brief"]
