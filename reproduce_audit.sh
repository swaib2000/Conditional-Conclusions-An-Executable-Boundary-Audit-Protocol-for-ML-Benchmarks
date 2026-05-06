#!/usr/bin/env bash
# Reviewer-facing reproduction script for the boundary audit artifacts.
#
# This script takes the JSON evidence files already in runs/ and produces every
# table, figure, and JSON referenced by the paper, in under 30 minutes on CPU
# (excluding the optional ERA5 slice download, which depends on network speed).
#
# Usage:
#   ./reproduce_audit.sh                 # all CPU steps, no network
#   ./reproduce_audit.sh --with-era5     # also pulls the 7 real ERA5 slices
#
# The intent is that a reviewer can clone the repo, install Python deps, and
# regenerate every numerical claim in the paper from the released artifacts.

set -euo pipefail

PYTHON="${PYTHON:-python3}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

WITH_ERA5=0
for arg in "$@"; do
    case "$arg" in
        --with-era5) WITH_ERA5=1 ;;
        *) echo "unknown arg: $arg" >&2; exit 2 ;;
    esac
done

echo "[reproduce] root=$ROOT python=$PYTHON"

# ---------------------------------------------------------------------------- #
# Precondition: spec validation. Each YAML spec is checked against the
# pydantic schema (boundary_audit/spec.py). Any failure aborts the run before
# any audit driver is invoked, so a malformed spec cannot quietly produce a
# stale or partial audit JSON. Skipped automatically if pydantic is missing.
# ---------------------------------------------------------------------------- #
echo "[reproduce] validating boundary-audit specs"
if PYTHONPATH=. "$PYTHON" -c "import pydantic" >/dev/null 2>&1; then
    for spec in boundary_audit/specs/*.yaml; do
        PYTHONPATH=. "$PYTHON" -m boundary_audit validate "$spec"
    done
else
    echo "[reproduce] pydantic not installed, skipping spec validation (install with: pip install 'pydantic>=2'  )"
fi

if (( WITH_ERA5 == 1 )); then
    echo "[reproduce] pulling real ERA5 slices from WB2 ARCO (network)"
    "$PYTHON" scripts/fetch_era5_real_slices.py
    echo "[reproduce] pulling expanded foundation-model panel from WB2 GCS (network)"
    "$PYTHON" scripts/fetch_wb2_forecasts.py
    echo "[reproduce] pulling foundation-model panel on real ERA5 local slices (network)"
    "$PYTHON" scripts/fetch_panel_on_real_slices.py
    echo "[reproduce] running lead-time sweep on Jul 2020 WB2 window (network)"
    "$PYTHON" scripts/lead_time_sweep.py
    echo "[reproduce] computing bootstrap CIs on the expanded panel"
    PYTHONPATH=. "$PYTHON" scripts/bootstrap_expanded_panel.py
fi

echo "[reproduce] running boundary audit + extended metrics + rank matrices"
PYTHONPATH=. "$PYTHON" scripts/build_audit_artifacts.py

echo "[reproduce] running bootstrap CIs over controlled subset"
PYTHONPATH=. "$PYTHON" scripts/compute_bootstrap_cis.py

echo "[reproduce] rendering LaTeX-formatted summary tables"
PYTHONPATH=. "$PYTHON" scripts/render_latex_tables.py

echo "[reproduce] artifacts written to runs/audits/ and runs/"
ls -1 runs/audits/
echo "[reproduce] done"
