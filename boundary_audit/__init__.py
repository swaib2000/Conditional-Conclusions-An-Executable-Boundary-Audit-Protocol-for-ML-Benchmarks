"""Benchmark Boundary Audit: a reusable protocol for asset- and metric-sensitive
evaluation claims.

Usage:
    from boundary_audit import audit
    report = audit.run(spec_path="boundary_audit/specs/oneforecast.yaml")
    audit.write(report, "runs/audits/oneforecast_audit.json")

The package is intentionally framework-agnostic. It does not depend on a specific
forecasting model. It consumes a benchmark *specification* (declared assets,
metric families, slice plans, claim ladder) and a directory of *evaluation
artifacts* (per-seed/slice JSONs or HDF5 prediction files), and produces a
single machine-readable audit report plus reviewer-facing diagnostics.
"""

from boundary_audit import assets, claim_ladder, metrics, slices
from boundary_audit.audit import run, write

__all__ = ["assets", "metrics", "slices", "claim_ladder", "run", "write"]
__version__ = "0.1.0"
