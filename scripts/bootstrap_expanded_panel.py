#!/usr/bin/env python3
"""Bootstrap CIs on the expanded model panel using saved per-IC arrays.

Inputs:
- ``runs/expanded_model_panel/<window>.json``       per-window panel runs
- ``runs/expanded_model_panel_local/<slice>.json``  per-slice panel runs

Each model entry now carries ``per_ic_sq_errors`` and ``per_ic_tail_sq_errors``
arrays (one entry per forecast point). We use those directly to:

- compute per-arm percentile-bootstrap 95\% CIs on RMSE and tail-RMSE
- compute paired bootstrap CIs for the (best - runner-up) RMSE delta
- record whether the CI excludes zero (i.e. a "clean win" with reviewer-readable
  uncertainty)

Output: ``runs/audits/expanded_panel_bootstrap.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from boundary_audit import bootstrap

WINDOW_PAYLOADS = ROOT / "runs" / "expanded_model_panel"
LOCAL_PAYLOADS = ROOT / "runs" / "expanded_model_panel_local"
N_BOOT = 4000
SEED = 0


def model_ci_block(model_row: dict) -> dict:
    sq = np.asarray(model_row.get("per_ic_sq_errors", []), dtype=np.float64)
    tail = np.asarray(model_row.get("per_ic_tail_sq_errors", []), dtype=np.float64)
    tail = tail[~np.isnan(tail)]
    out = {
        "model": model_row["model"],
        "n_forecasts": int(model_row.get("n_forecasts", 0)),
    }
    if sq.size:
        ci = bootstrap.bootstrap_rmse_ci(sq, n_boot=N_BOOT, seed=SEED)
        out.update(
            {
                "rmse": ci["rmse"],
                "rmse_lo": ci["lo"],
                "rmse_hi": ci["hi"],
            }
        )
    if tail.size:
        ci = bootstrap.bootstrap_rmse_ci(tail, n_boot=N_BOOT, seed=SEED)
        out.update(
            {
                "tail_rmse": ci["rmse"],
                "tail_rmse_lo": ci["lo"],
                "tail_rmse_hi": ci["hi"],
            }
        )
    return out


def best_vs_runner_up(rows: list[dict], metric: str, sq_field: str) -> dict:
    sortable = [r for r in rows if r.get(sq_field)]
    if len(sortable) < 2:
        return {}
    sortable.sort(key=lambda r: r[metric])
    best, runner = sortable[0], sortable[1]
    sq_b = np.asarray(best[sq_field], dtype=np.float64)
    sq_r = np.asarray(runner[sq_field], dtype=np.float64)
    if metric.startswith("tail_"):
        sq_b = sq_b[~np.isnan(sq_b)]
        sq_r = sq_r[~np.isnan(sq_r)]
    n_paired = min(sq_b.size, sq_r.size)
    if n_paired < 2:
        return {}
    ci = bootstrap.paired_delta_ci(sq_b[:n_paired], sq_r[:n_paired], n_boot=N_BOOT, seed=SEED)
    perm = bootstrap.permutation_p_value(sq_b[:n_paired], sq_r[:n_paired], n_perm=5000, seed=SEED)
    return {
        "metric": metric,
        "best_model": best["model"],
        "runner_up": runner["model"],
        "best_score": best[metric],
        "runner_up_score": runner[metric],
        "delta": ci["delta"],
        "delta_lo": ci["lo"],
        "delta_hi": ci["hi"],
        "ci_excludes_zero": (ci["hi"] < 0) or (ci["lo"] > 0),
        "perm_p_value": perm["p_value"],
        "n_paired": int(n_paired),
    }


def process_collection(rows: list[dict], id_key: str) -> list[dict]:
    out = []
    for entry in rows:
        models = entry["models"]
        bootstrapped = [model_ci_block(m) for m in models]
        out.append(
            {
                id_key: entry[id_key],
                "models": bootstrapped,
                "best_vs_runner_up_aggregate": best_vs_runner_up(
                    models, "aggregate_rmse", "per_ic_sq_errors"
                ),
                "best_vs_runner_up_tail": best_vs_runner_up(
                    models, "tail_rmse", "per_ic_tail_sq_errors"
                ),
            }
        )
    return out


def _holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjustment over an arbitrary family."""
    pairs = [(p, i) for i, p in enumerate(p_values)]
    pairs.sort()
    m = len(pairs)
    adj = [0.0] * m
    running = 0.0
    for rank, (p, idx) in enumerate(pairs):
        candidate = (m - rank) * p
        running = max(running, candidate)
        adj[idx] = min(running, 1.0)
    return adj


def _bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    return [min(1.0, m * p) for p in p_values]


def _attach_joint_corrections(payloads: dict) -> dict:
    """Apply Holm and Bonferroni across the full (windows + slices) x (agg, tail)
    family and write the per-comparison corrected p-values back into each
    comparison block. Also writes a top-level ``family_wise_correction`` summary
    so reviewers can read the verdict directly from the audit JSON."""
    family = []
    keys = []  # (collection, idx, metric_block) -> position in family
    for collection in ("windows", "slices"):
        for i, entry in enumerate(payloads.get(collection, [])):
            for mb in ("best_vs_runner_up_aggregate", "best_vs_runner_up_tail"):
                m = entry.get(mb)
                if not m:
                    continue
                family.append(float(m["perm_p_value"]))
                keys.append((collection, i, mb))
    holm = _holm(family)
    bonf = _bonferroni(family)
    n_survive_holm = sum(1 for p in holm if p <= 0.05)
    n_survive_bonf = sum(1 for p in bonf if p <= 0.05)
    for (collection, i, mb), ph, pb in zip(keys, holm, bonf):
        payloads[collection][i][mb]["perm_p_value_holm_family"] = ph
        payloads[collection][i][mb]["perm_p_value_bonferroni_family"] = pb
        payloads[collection][i][mb]["survives_holm_family_at_005"] = ph <= 0.05
        payloads[collection][i][mb]["survives_bonferroni_family_at_005"] = pb <= 0.05
    payloads["family_wise_correction"] = {
        "family_size": len(family),
        "family_definition": "all (window x metric) and (slice x metric) comparisons",
        "n_survive_holm_at_005": n_survive_holm,
        "n_survive_bonferroni_at_005": n_survive_bonf,
        "max_holm_p": max(holm) if holm else None,
        "max_bonferroni_p": max(bonf) if bonf else None,
    }
    return payloads


def main():
    payloads = {"schema": "expanded_panel_bootstrap/v1", "windows": [], "slices": []}

    win_summary = WINDOW_PAYLOADS / "expanded_model_panel_summary.json"
    if win_summary.exists():
        d = json.loads(win_summary.read_text())
        payloads["windows"] = process_collection(d["windows"], "window_id")

    loc_summary = LOCAL_PAYLOADS / "expanded_panel_local_summary.json"
    if loc_summary.exists():
        d = json.loads(loc_summary.read_text())
        payloads["slices"] = process_collection(d["slices"], "slice_id")

    payloads = _attach_joint_corrections(payloads)

    out_path = ROOT / "runs" / "audits" / "expanded_panel_bootstrap.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payloads, indent=2, default=float))
    n_clean = sum(
        1
        for collection in (payloads["windows"], payloads["slices"])
        for entry in collection
        for k in ("best_vs_runner_up_aggregate", "best_vs_runner_up_tail")
        if entry.get(k, {}).get("ci_excludes_zero")
    )
    print(
        f"[expanded-panel-bootstrap] wrote {out_path} "
        f"(windows={len(payloads['windows'])} slices={len(payloads['slices'])} "
        f"clean_wins_with_CI_excluding_zero={n_clean})"
    )


if __name__ == "__main__":
    main()
