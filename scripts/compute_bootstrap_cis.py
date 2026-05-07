#!/usr/bin/env python3
"""Bootstrap CIs and paired permutation tests for the controlled subset.

Inputs are the per-seed validation JSONs already in ``runs/``. Each JSON
includes ``per_init_mse`` arrays under ``baseline.metrics`` (coarse upsampling)
and top-level ``metrics`` (full regional). These arrays are the right unit for
bootstrapping because they correspond one-to-one to the paper's evaluation
points (initial conditions in the local subset).

For each (data fraction, seed) row we report:
- per-arm bootstrap CIs for RMSE,
- paired bootstrap CI for the RMSE delta (full - coarse),
- paired permutation p-value (two-sided),
- Holm-adjusted p-values across seeds within each fraction.

We also pool across seeds within each fraction to get a tighter CI on the
headline ordering, which is what reviewers usually want first.

Output: ``runs/bootstrap_ci_summary.{json,csv}``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from boundary_audit import bootstrap


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"


VALIDATION_FILES = {
    10: [RUNS / f"real_validation_seed{s}.json" for s in (0, 1, 2)],
    25: [RUNS / f"real_validation_25_seed{s}.json" for s in (0, 1, 2)],
    50: [RUNS / f"real_validation_50_seed{s}.json" for s in (0, 1, 2)],
    75: [RUNS / f"real_validation_75_seed{s}.json" for s in (0, 1, 2)],
    100: [RUNS / f"real_validation_100_seed{s}.json" for s in (0, 1, 2)],
}


def load_per_init(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open() as fh:
        d = json.load(fh)
    full = np.asarray(d["metrics"]["per_init_mse"], dtype=np.float64)
    coarse = np.asarray(d["baseline"]["metrics"]["per_init_mse"], dtype=np.float64)
    return full, coarse


def summarize_fraction(
    files: list[Path], fraction: int, n_boot: int, n_perm: int, seed: int
) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    pooled_full, pooled_coarse = [], []
    p_values = []
    for path in files:
        if not path.exists():
            continue
        full, coarse = load_per_init(path)
        seed_label = path.stem.split("_seed")[-1]
        full_ci = bootstrap.bootstrap_rmse_ci(full, n_boot=n_boot, seed=seed)
        coarse_ci = bootstrap.bootstrap_rmse_ci(coarse, n_boot=n_boot, seed=seed)
        delta_ci = bootstrap.paired_delta_ci(full, coarse, n_boot=n_boot, seed=seed)
        perm = bootstrap.permutation_p_value(full, coarse, n_perm=n_perm, seed=seed)
        rows.append(
            {
                "fraction": fraction,
                "seed": seed_label,
                "json": str(path.relative_to(ROOT)),
                "n_ic": int(full.size),
                "rmse_full": full_ci["rmse"],
                "rmse_full_lo": full_ci["lo"],
                "rmse_full_hi": full_ci["hi"],
                "rmse_coarse": coarse_ci["rmse"],
                "rmse_coarse_lo": coarse_ci["lo"],
                "rmse_coarse_hi": coarse_ci["hi"],
                "delta_full_minus_coarse": delta_ci["delta"],
                "delta_lo": delta_ci["lo"],
                "delta_hi": delta_ci["hi"],
                "delta_tail_prob_opposite_sign": delta_ci["tail_prob_opposite_sign"],
                "perm_p_value": perm["p_value"],
            }
        )
        pooled_full.append(full)
        pooled_coarse.append(coarse)
        p_values.append(perm["p_value"])

    holm = bootstrap.holm_bonferroni(p_values) if p_values else []
    for r, adj in zip(rows, holm):
        r["perm_p_value_holm"] = adj

    if pooled_full:
        all_full = np.concatenate(pooled_full)
        all_coarse = np.concatenate(pooled_coarse)
        pooled = {
            "n_ic_pooled": int(all_full.size),
            "rmse_full_ci": bootstrap.bootstrap_rmse_ci(all_full, n_boot=n_boot, seed=seed),
            "rmse_coarse_ci": bootstrap.bootstrap_rmse_ci(all_coarse, n_boot=n_boot, seed=seed),
            "paired_delta_ci": bootstrap.paired_delta_ci(
                all_full, all_coarse, n_boot=n_boot, seed=seed
            ),
            "paired_delta_ci_bca": bootstrap.paired_delta_ci_bca(
                all_full, all_coarse, n_boot=n_boot, seed=seed
            ),
            "perm_test": bootstrap.permutation_p_value(
                all_full, all_coarse, n_perm=n_perm, seed=seed
            ),
        }
    else:
        pooled = {}
    return rows, pooled


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-json", type=Path, default=RUNS / "bootstrap_ci_summary.json")
    parser.add_argument("--out-csv", type=Path, default=RUNS / "bootstrap_ci_summary.csv")
    parser.add_argument("--n-boot", type=int, default=4000)
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    pooled_by_fraction: dict[str, dict] = {}
    for frac, files in sorted(VALIDATION_FILES.items()):
        rows, pooled = summarize_fraction(
            files, fraction=frac, n_boot=args.n_boot, n_perm=args.n_perm, seed=args.seed
        )
        all_rows.extend(rows)
        if pooled:
            pooled_by_fraction[str(frac)] = pooled

    # ---- Shared fraction ordering (used by Stouffer + Holm-5 below) ------ #
    fractions_sorted = sorted(pooled_by_fraction.keys(), key=int)

    # ---- Stouffer combination of per-seed p-values per fraction --------- #
    # Pooling across seeds (the existing pooled_by_fraction pathway) gives one
    # p-value per fraction by concatenating per-IC arrays before bootstrapping.
    # Stouffer instead combines the *per-seed* p-values via the standard
    # Z-transform: Z = sum(Phi^{-1}(1 - p_s)) / sqrt(n_s), then a one-sided
    # tail probability. The two summaries answer slightly different questions
    # (pooling assumes seeds share a common population of ICs; Stouffer treats
    # seeds as independent replications). Reporting both is a defensible
    # cross-check; we expect them to disagree mildly because the per-seed
    # subsets overlap heavily but the bootstrap variance differs across seeds.
    from math import erf, sqrt

    def _ppf_norm(p: float) -> float:
        # Acklam approximation, accurate to ~1e-9 across (0, 1).
        a = [-3.969683028665376e+01,  2.209460984245205e+02,
             -2.759285104469687e+02,  1.383577518672690e+02,
             -3.066479806614716e+01,  2.506628277459239e+00]
        b = [-5.447609879822406e+01,  1.615858368580409e+02,
             -1.556989798598866e+02,  6.680131188771972e+01,
             -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01,
             -2.400758277161838e+00, -2.549732539343734e+00,
              4.374664141464968e+00,  2.938163982698783e+00]
        d = [ 7.784695709041462e-03,  3.224671290700398e-01,
              2.445134137142996e+00,  3.754408661907416e+00]
        plow, phigh = 0.02425, 1 - 0.02425
        if p < plow:
            q = (-2 * np.log(p)) ** 0.5
            return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                   ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
        if p > phigh:
            q = (-2 * np.log(1 - p)) ** 0.5
            return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / \
                    ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1)
        q = p - 0.5
        r = q * q
        return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / \
               (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1)

    def _norm_cdf(z: float) -> float:
        return 0.5 * (1 + erf(z / sqrt(2)))

    stouffer_table = {}
    eps = 1.0 / (2.0 * args.n_perm)  # clip per-seed p to avoid +/- inf
    for frac in fractions_sorted:
        seed_rows = [r for r in all_rows if str(r["fraction"]) == frac]
        if len(seed_rows) < 2:
            continue
        z_vals = []
        for r in seed_rows:
            p_s = float(r["perm_p_value"])
            p_clip = min(max(p_s, eps), 1 - eps)
            # The two arms are paired; the alternative is full < coarse, so
            # we treat the two-sided perm p as a half-tail and convert
            # accordingly when the observed delta is negative (which is
            # always the case in this sweep). Equivalently, since we report
            # two-sided p throughout the paper, we keep the Stouffer
            # combination two-sided as well by reflecting through the
            # observed-direction sign.
            delta = float(r["delta_full_minus_coarse"])
            tail_p = p_clip / 2.0
            tail_p = min(max(tail_p, eps), 1 - eps)
            z = _ppf_norm(1 - tail_p)
            if delta > 0:
                z = -z
            z_vals.append(z)
        n_s = len(z_vals)
        z_combined = sum(z_vals) / (n_s ** 0.5)
        # Convert back to a two-sided p: observed direction is full < coarse
        # (z_combined large positive) so two-sided p = 2 * (1 - Phi(|z|))
        p_two_sided = 2.0 * (1 - _norm_cdf(abs(z_combined)))
        stouffer_table[frac] = {
            "n_seeds": n_s,
            "per_seed_p_values": [float(r["perm_p_value"]) for r in seed_rows],
            "z_combined": float(z_combined),
            "p_two_sided": float(p_two_sided),
        }
    summary_stouffer = {
        "schema": "stouffer_per_fraction/v1",
        "note": (
            "Stouffer combination of per-seed permutation p-values within "
            "each fraction; complement to pooled_by_fraction which pools "
            "per-IC squared errors across seeds before testing."
        ),
        "table": stouffer_table,
    }

    # ---- Holm-5 across pooled-by-fraction permutation p-values ------------ #
    # The original paper applies Holm step-down across seeds *within* a
    # fraction. Reviewers also want to see a family-wise correction across
    # the five fractions themselves; this is more conservative and pre-empts
    # the "you ran five tests, show me the FWER-controlled verdict" question.
    # We restrict the family to the aggregate-RMSE pooled permutation p-values
    # because per-IC tail-RMSE arrays are not in the released evidence; a
    # Holm-10 across (5 fractions x 2 metrics) would require re-evaluating
    # tail squared-errors from prediction tensors, which is out of scope for
    # the CPU-only reproduce_audit.sh path.
    pooled_p = [
        pooled_by_fraction[f]["perm_test"]["p_value"] for f in fractions_sorted
    ]
    pooled_holm = bootstrap.holm_bonferroni(pooled_p) if pooled_p else []
    holm5_table = {
        f: {
            "perm_p_value": pooled_p[i],
            "perm_p_value_holm_across_fractions": pooled_holm[i],
            "survives_holm5_at_005": pooled_holm[i] <= 0.05,
        }
        for i, f in enumerate(fractions_sorted)
    }
    for f, entry in holm5_table.items():
        pooled_by_fraction[f]["perm_test"]["p_value_holm_across_fractions"] = entry[
            "perm_p_value_holm_across_fractions"
        ]
        pooled_by_fraction[f]["perm_test"]["survives_holm5_at_005"] = entry[
            "survives_holm5_at_005"
        ]

    summary = {
        "schema": "bootstrap_ci/v1",
        "n_boot": args.n_boot,
        "n_perm": args.n_perm,
        "rng_seed": args.seed,
        "per_seed_rows": all_rows,
        "pooled_by_fraction": pooled_by_fraction,
        "stouffer_per_fraction": summary_stouffer,
        "holm5_across_fractions": {
            "family_size": len(pooled_p),
            "family_metric": "aggregate_rmse_pooled_perm_p",
            "table": holm5_table,
            "note": (
                "Holm step-down across the five pooled-by-fraction perm p-values. "
                "Family is restricted to aggregate RMSE because per-IC tail-RMSE "
                "arrays are not in the released evidence."
            ),
        },
    }
    args.out_json.write_text(json.dumps(summary, indent=2, default=float))

    if args.out_csv and all_rows:
        fieldnames = sorted({k for r in all_rows for k in r})
        with args.out_csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            for r in all_rows:
                w.writerow(r)

    print(f"Wrote summary: {args.out_json} ({len(all_rows)} per-seed rows)")
    if args.out_csv:
        print(f"Wrote CSV: {args.out_csv}")
    for frac, agg in pooled_by_fraction.items():
        d = agg["paired_delta_ci"]
        full = agg["rmse_full_ci"]
        coarse = agg["rmse_coarse_ci"]
        p = agg["perm_test"]["p_value"]
        print(
            f"  fraction {frac:>3}%: full={full['rmse']:.3f}[{full['lo']:.3f},{full['hi']:.3f}] "
            f"coarse={coarse['rmse']:.3f}[{coarse['lo']:.3f},{coarse['hi']:.3f}] "
            f"delta={d['delta']:+.3f}[{d['lo']:+.3f},{d['hi']:+.3f}] perm_p={p:.4f}"
        )


if __name__ == "__main__":
    main()
