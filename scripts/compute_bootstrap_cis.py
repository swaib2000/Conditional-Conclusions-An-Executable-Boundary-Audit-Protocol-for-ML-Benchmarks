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
    fractions_sorted = sorted(pooled_by_fraction.keys(), key=int)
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
