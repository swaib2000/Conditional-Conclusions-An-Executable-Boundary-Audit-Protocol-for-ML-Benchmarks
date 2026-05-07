"""Detectors used by the spec-free reviewer audit mode.

Each detector runs in its own time budget, returns a ``DetectorResult``, and
must never raise into the runner. Failures degrade to verdict
``unchecked``.
"""

from boundary_audit.review.detectors.base import (
    Detector,
    DetectorResult,
    Finding,
)

__all__ = ["Detector", "DetectorResult", "Finding"]
