"""End-to-end audit driver.

Reads a benchmark spec (YAML or JSON), classifies declared assets, runs the
metric-rank-correlation analysis on supplied result CSVs, evaluates the claim
ladder against the local artifact tree, and writes a single audit JSON.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from boundary_audit import assets as assets_mod
from boundary_audit import claim_ladder as cl_mod
from boundary_audit import slices as slice_mod


def _load_spec(spec_path: Path) -> dict:
    text = spec_path.read_text()
    if spec_path.suffix.lower() in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError(
                "PyYAML is required to read .yaml specs. "
                "Use a .json spec or install PyYAML."
            ) from exc
        return yaml.safe_load(text)
    return json.loads(text)


def run(spec_path: str | Path, repo_root: str | Path | None = None) -> dict:
    """Run the audit defined by ``spec_path`` and return the report dict.

    ``repo_root`` defaults to the parent of the spec file when not provided
    explicitly. Asset paths in the spec are resolved relative to ``repo_root``.
    """
    spec_path = Path(spec_path).resolve()
    spec = _load_spec(spec_path)
    if repo_root is None:
        repo_root = (
            Path(spec.get("repo_root", "."))
            if spec.get("repo_root")
            else spec_path.parents[2]
        )
    repo_root = Path(repo_root).resolve()

    asset_report = assets_mod.audit_assets(spec.get("assets", []), repo_root)
    slice_records = spec.get("slice_evidence", [])
    slice_summary = slice_mod.stability_summary(slice_records)
    by_provenance = slice_mod.split_by_provenance(slice_records)
    claims = cl_mod.evaluate(spec.get("claims", []), repo_root)
    claims_summary = cl_mod.summary(claims)

    return {
        "schema_version": "boundary_audit/v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "spec_file": str(spec_path),
        "benchmark": {
            "name": spec.get("benchmark", {}).get("name"),
            "version": spec.get("benchmark", {}).get("version"),
            "license": spec.get("benchmark", {}).get("license"),
            "homepage": spec.get("benchmark", {}).get("homepage"),
        },
        "assets": asset_report.to_dict(),
        "slice_evidence": {
            "rows": slice_records,
            "summary": slice_summary,
            "by_provenance_counts": {k: len(v) for k, v in by_provenance.items()},
        },
        "metric_rank": spec.get("metric_rank_evidence", {}),
        "claims": {
            "rows": [c.to_dict() for c in claims],
            "summary": claims_summary,
        },
        "headline_findings": _headline(asset_report, slice_summary, claims_summary),
    }


def _headline(asset_report, slice_summary, claims_summary) -> dict:
    asset_dict = asset_report.to_dict()["summary"]
    return {
        "asset_complete_for_official_path": asset_dict["is_asset_complete_for_official_path"],
        "missing_official_assets": asset_dict["missing_official_assets"],
        "n_slices": slice_summary["n_slices"],
        "metric_flip_count": slice_summary["metric_flips"],
        "claim_status_counts": {
            "supported": len(claims_summary["supported_claim_ids"]),
            "partial": len(claims_summary["partial_claim_ids"]),
            "unsupported": len(claims_summary["unsupported_claim_ids"]),
        },
    }


def write(report: dict, out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=False))
    return out_path


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run a benchmark boundary audit.")
    parser.add_argument("--spec", required=True, type=Path, help="YAML/JSON spec file.")
    parser.add_argument("--out", required=True, type=Path, help="Output audit JSON path.")
    parser.add_argument("--repo-root", type=Path, default=None)
    args = parser.parse_args()

    report = run(args.spec, repo_root=args.repo_root)
    out = write(report, args.out)
    headline = report["headline_findings"]
    print(json.dumps(headline, indent=2))
    print(f"Wrote audit report to: {out}")


if __name__ == "__main__":
    main()
