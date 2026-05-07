"""Spec-free reviewer audit mode.

The ``review`` subcommand runs without a benchmark spec. It clones (or opens)
a candidate repository, runs eight light-weight detectors, and emits a
markdown + JSON report a reviewer can read in ~90 seconds.

It complements ``audit.run`` (spec-driven, evidence-checked, claim-status
JSON) by providing the entry point a reviewer needs *before* a spec exists.
"""

from boundary_audit.review.detectors.base import DetectorResult, Finding

__all__ = ["DetectorResult", "Finding"]
