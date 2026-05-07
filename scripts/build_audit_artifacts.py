#!/usr/bin/env python3
"""Build all audit artifacts in a single pass.

Outputs:
- ``runs/audits/oneforecast_audit.json``        boundary audit for the case study
- ``runs/audits/weatherbench2_audit.json``      boundary audit for WB2
- ``runs/audits/chaosbench_audit.json``         boundary audit for ChaosBench
- ``runs/audits/extended_metrics.json``         extended metrics on existing predictions
- ``runs/audits/chaosbench_metric_rank.json``   model x metric Spearman matrix
- ``runs/audits/cross_slice_bootstrap.json``    bootstrap CIs on cross-slice deltas

Run:
    PYTHONPATH=. python scripts/build_audit_artifacts.py

This is the script the reviewer reproduction shell script calls.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import h5py
import numpy as np

from boundary_audit import audit, bootstrap, metrics, rank


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
AUDITS = RUNS / "audits"


# --------------------------------------------------------------------------- #
# Step 1: run boundary audits                                                 #
# --------------------------------------------------------------------------- #


def run_boundary_audits() -> None:
    AUDITS.mkdir(parents=True, exist_ok=True)
    specs = {
        "oneforecast": ROOT / "boundary_audit" / "specs" / "oneforecast.yaml",
        "weatherbench2": ROOT / "boundary_audit" / "specs" / "weatherbench2.yaml",
        "chaosbench": ROOT / "boundary_audit" / "specs" / "chaosbench.yaml",
        "helm_lite": ROOT / "boundary_audit" / "specs" / "helm_lite.yaml",
        "robustbench_imagenetc": ROOT / "boundary_audit" / "specs" / "robustbench_imagenetc.yaml",
    }
    for name, spec in specs.items():
        report = audit.run(spec, repo_root=ROOT)
        out = AUDITS / f"{name}_audit.json"
        audit.write(report, out)
        print(f"  audit: {name} -> {out}")


# --------------------------------------------------------------------------- #
# Step 2: extended metrics on the controlled subset predictions               #
# --------------------------------------------------------------------------- #


PRED_PAIRS = {
    10: [
        (RUNS / f"real_full_seed{s}.h5", RUNS / f"real_coarse_upsample_seed{s}.h5")
        for s in (0, 1, 2)
    ],
    25: [
        (RUNS / f"real25_full_seed{s}.h5", RUNS / f"real25_coarse_upsample_seed{s}.h5")
        for s in (1, 2)
    ],
}


def _load_pair(full_path: Path, coarse_path: Path):
    with h5py.File(full_path, "r") as f:
        gt = f["ground_truth"][:].astype(np.float64)
        full = f["predicted"][:].astype(np.float64)
    with h5py.File(coarse_path, "r") as f:
        coarse = f["predicted"][:].astype(np.float64)
    return gt, full, coarse


def _flatten_for_metrics(arr: np.ndarray) -> np.ndarray:
    """Reshape (n_init, horizon, channel, lat, lon) -> (n_init*horizon, channel, lat, lon)."""
    n_init, horizon = arr.shape[:2]
    return arr.reshape(n_init * horizon, *arr.shape[2:])


def build_extended_metrics() -> dict:
    rows: list[dict] = []
    for fraction, pairs in PRED_PAIRS.items():
        for full_path, coarse_path in pairs:
            if not full_path.exists() or not coarse_path.exists():
                continue
            gt, full, coarse = _load_pair(full_path, coarse_path)
            gt_f = _flatten_for_metrics(gt)
            full_f = _flatten_for_metrics(full)
            coarse_f = _flatten_for_metrics(coarse)
            climatology = gt_f.mean(axis=0, keepdims=True)
            full_metrics = metrics.evaluate_all(full_f, gt_f, climatology=climatology)
            coarse_metrics = metrics.evaluate_all(coarse_f, gt_f, climatology=climatology)
            seed = full_path.stem.split("_seed")[-1]
            rows.append(
                {
                    "fraction": fraction,
                    "seed": seed,
                    "full": full_metrics,
                    "coarse": coarse_metrics,
                    "delta_full_minus_coarse": {
                        k: full_metrics[k] - coarse_metrics[k]
                        for k in full_metrics
                        if isinstance(full_metrics[k], (int, float))
                        and isinstance(coarse_metrics[k], (int, float))
                    },
                }
            )
    out = {
        "schema": "extended_metrics/v1",
        "metric_families": metrics.METRIC_FAMILIES,
        "rows": rows,
    }
    AUDITS.mkdir(parents=True, exist_ok=True)
    (AUDITS / "extended_metrics.json").write_text(json.dumps(out, indent=2, default=float))

    # Pretty CSV summary for the appendix.
    if rows:
        all_metrics = sorted(rows[0]["full"].keys())
        csv_path = AUDITS / "extended_metrics.csv"
        with csv_path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(
                ["fraction", "seed", "arm", *all_metrics]
            )
            for r in rows:
                for arm in ("full", "coarse"):
                    w.writerow(
                        [r["fraction"], r["seed"], arm]
                        + [r[arm].get(m) for m in all_metrics]
                    )
        print(f"  extended metrics -> {AUDITS / 'extended_metrics.json'} ({len(rows)} rows)")
    return out


# --------------------------------------------------------------------------- #
# Step 3: ChaosBench metric-rank correlation matrix                           #
# --------------------------------------------------------------------------- #


def chaosbench_metric_rank() -> dict:
    summary_path = RUNS / "chaosbench_auxiliary" / "chaosbench_metric_sensitivity_summary.json"
    by_lead = RUNS / "chaosbench_auxiliary" / "chaosbench_metric_sensitivity_by_lead.csv"
    if not summary_path.exists() or not by_lead.exists():
        print("  chaosbench: skipping rank matrix (logs missing)")
        return {}

    summary = json.loads(summary_path.read_text())
    models = summary["models"]
    metric_names = summary["metrics"]

    averaged: dict[str, dict[str, float]] = {}
    with by_lead.open() as fh:
        reader = csv.DictReader(fh)
        sums: dict[tuple[str, str], float] = {}
        counts: dict[tuple[str, str], int] = {}
        for row in reader:
            for m in metric_names:
                for model in models:
                    key = f"{m}_{model}_raw_mean"
                    if key in row and row[key]:
                        try:
                            v = float(row[key])
                        except ValueError:
                            continue
                        sums[(m, model)] = sums.get((m, model), 0.0) + v
                        counts[(m, model)] = counts.get((m, model), 0) + 1
        for (m, model), s in sums.items():
            averaged.setdefault(m, {})[model] = s / counts[(m, model)]

    rows: list[dict] = []
    for model in models:
        row = {"model": model}
        for m in metric_names:
            row[m] = averaged.get(m, {}).get(model, float("nan"))
        rows.append(row)

    matrix = rank.correlation_matrix(rows, metric_names, higher_is_better=set())
    out = {
        "schema": "metric_rank/v1",
        "models": models,
        "metric_names": metric_names,
        "rows": rows,
        "rank_matrix": matrix,
    }
    AUDITS.mkdir(parents=True, exist_ok=True)
    (AUDITS / "chaosbench_metric_rank.json").write_text(
        json.dumps(out, indent=2, default=float)
    )
    print(
        f"  chaosbench metric rank -> {AUDITS / 'chaosbench_metric_rank.json'} "
        f"({len(matrix['ranking_divergences'])} divergences)"
    )
    return out


# --------------------------------------------------------------------------- #
# Step 4: bootstrap CIs on cross-slice deltas                                 #
# --------------------------------------------------------------------------- #


def cross_slice_bootstrap(n_boot: int = 4000, n_perm: int = 10000, seed: int = 0) -> dict:
    base = RUNS / "cross_slice_multi"
    if not base.exists():
        return {}
    rows = []
    for slice_dir in sorted(base.iterdir()):
        if not slice_dir.is_dir():
            continue
        comp = slice_dir / "comparison.json"
        if not comp.exists():
            continue
        d = json.loads(comp.read_text())
        full = np.asarray(d["metrics"]["per_init_mse"], dtype=np.float64)
        coarse = np.asarray(d["baseline"]["metrics"]["per_init_mse"], dtype=np.float64)
        full_ci = bootstrap.bootstrap_rmse_ci(full, n_boot=n_boot, seed=seed)
        coarse_ci = bootstrap.bootstrap_rmse_ci(coarse, n_boot=n_boot, seed=seed)
        delta_ci = bootstrap.paired_delta_ci(full, coarse, n_boot=n_boot, seed=seed)
        perm = bootstrap.permutation_p_value(full, coarse, n_perm=n_perm, seed=seed)
        rows.append(
            {
                "slice_id": slice_dir.name,
                "n_ic": int(full.size),
                "rmse_full": full_ci["rmse"],
                "rmse_full_lo": full_ci["lo"],
                "rmse_full_hi": full_ci["hi"],
                "rmse_coarse": coarse_ci["rmse"],
                "rmse_coarse_lo": coarse_ci["lo"],
                "rmse_coarse_hi": coarse_ci["hi"],
                "delta": delta_ci["delta"],
                "delta_lo": delta_ci["lo"],
                "delta_hi": delta_ci["hi"],
                "perm_p_value": perm["p_value"],
            }
        )
    holm = bootstrap.holm_bonferroni([r["perm_p_value"] for r in rows]) if rows else []
    for r, adj in zip(rows, holm):
        r["perm_p_value_holm"] = adj
    out = {"schema": "cross_slice_bootstrap/v1", "rows": rows}
    (AUDITS / "cross_slice_bootstrap.json").write_text(json.dumps(out, indent=2, default=float))
    print(f"  cross-slice bootstrap -> {AUDITS / 'cross_slice_bootstrap.json'} ({len(rows)} slices)")
    return out


# --------------------------------------------------------------------------- #
# main                                                                        #
# --------------------------------------------------------------------------- #


def expanded_panel_rank_matrix() -> dict:
    """Build a per-window metric-rank correlation matrix on the expanded model
    panel (persistence / blurred / climatology / graphcast / pangu / hres).
    """
    summary_path = RUNS / "expanded_model_panel" / "expanded_model_panel_summary.json"
    if not summary_path.exists():
        print("  expanded panel: skipping (run scripts/fetch_wb2_forecasts.py)")
        return {}
    d = json.loads(summary_path.read_text())
    out_per_window: dict[str, dict] = {}
    metric_names = ["aggregate_rmse", "tail_rmse"]
    for window in d["windows"]:
        rows = [
            {"model": m["model"], **{k: m[k] for k in metric_names}}
            for m in window["models"]
        ]
        if len(rows) < 2:
            continue
        out_per_window[window["window_id"]] = rank.correlation_matrix(
            rows, metric_names, higher_is_better=set()
        )
    out = {
        "schema": "expanded_panel_rank/v1",
        "metric_names": metric_names,
        "per_window": out_per_window,
    }
    AUDITS.mkdir(parents=True, exist_ok=True)
    (AUDITS / "expanded_panel_rank.json").write_text(json.dumps(out, indent=2, default=float))
    print(
        f"  expanded panel rank -> {AUDITS / 'expanded_panel_rank.json'} "
        f"({len(out_per_window)} windows)"
    )
    return out


def main() -> None:
    print(f"[build_audit_artifacts] writing to {AUDITS}")
    AUDITS.mkdir(parents=True, exist_ok=True)
    run_boundary_audits()
    build_extended_metrics()
    chaosbench_metric_rank()
    expanded_panel_rank_matrix()
    cross_slice_bootstrap()
    print("[build_audit_artifacts] done")


if __name__ == "__main__":
    main()
