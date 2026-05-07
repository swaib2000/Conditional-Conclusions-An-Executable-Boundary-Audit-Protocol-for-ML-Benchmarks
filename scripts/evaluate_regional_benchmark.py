#!/usr/bin/env python3
"""Evaluate OneForecast regional predictions and compare against an ablation."""

import argparse
import csv
import json
import math
from pathlib import Path

import h5py
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--label", default="full", type=str)
    parser.add_argument("--baseline-results", type=Path, default=None)
    parser.add_argument("--baseline-label", default="ablation", type=str)
    parser.add_argument("--stats-json", type=Path, default=None)
    parser.add_argument("--baseline-stats-json", type=Path, default=None)
    parser.add_argument("--extreme-quantile", type=float, default=0.9)
    parser.add_argument(
        "--extreme-source",
        choices=["error", "target_magnitude"],
        default="error",
    )
    parser.add_argument("--init-start", type=int, default=0)
    parser.add_argument("--init-end", type=int, default=None)
    parser.add_argument("--horizon-start", type=int, default=0)
    parser.add_argument("--horizon-end", type=int, default=None)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--smoke_mode", action="store_true")
    return parser.parse_args()


def load_results(path: Path):
    with h5py.File(path, "r") as handle:
        truth = handle["ground_truth"][:]
        pred = handle["predicted"][:]
    return truth.astype(np.float64), pred.astype(np.float64)


def slice_results(truth, pred, args):
    init_slice = slice(args.init_start, args.init_end)
    horizon_slice = slice(args.horizon_start, args.horizon_end)
    return truth[init_slice, horizon_slice], pred[init_slice, horizon_slice]


def compute_summary(truth, pred, extreme_quantile, extreme_source):
    se = np.square(pred - truth)
    ae = np.abs(pred - truth)

    mse = float(se.mean())
    rmse = float(math.sqrt(mse))

    if extreme_source == "error":
        selector_source = ae
    else:
        selector_source = np.abs(truth)

    threshold = float(np.quantile(selector_source, extreme_quantile))
    extreme_mask = selector_source >= threshold
    extreme_mse = float(se[extreme_mask].mean())
    extreme_rmse = float(math.sqrt(extreme_mse))
    extreme_mae = float(ae[extreme_mask].mean())

    per_horizon_mse = se.mean(axis=(0, 2, 3, 4))
    per_init_mse = se.mean(axis=(1, 2, 3, 4))
    per_channel_mse = se.mean(axis=(0, 1, 3, 4))

    return {
        "mse": mse,
        "rmse": rmse,
        "extreme_threshold": threshold,
        "extreme_mse": extreme_mse,
        "extreme_rmse": extreme_rmse,
        "extreme_mae": extreme_mae,
        "extreme_fraction": float(extreme_mask.mean()),
        "per_horizon_mse": per_horizon_mse.tolist(),
        "per_init_mse": per_init_mse.tolist(),
        "per_channel_mse": per_channel_mse.tolist(),
    }


def load_stats(path: Path | None):
    if path is None or not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def compare_against_baseline(full_metrics, baseline_metrics):
    full_horizon = np.array(full_metrics["per_horizon_mse"], dtype=np.float64)
    base_horizon = np.array(baseline_metrics["per_horizon_mse"], dtype=np.float64)
    horizon_delta = full_horizon - base_horizon

    full_init = np.array(full_metrics["per_init_mse"], dtype=np.float64)
    base_init = np.array(baseline_metrics["per_init_mse"], dtype=np.float64)
    init_delta = full_init - base_init

    best_horizons = np.argsort(horizon_delta)[:5].tolist()
    worst_horizons = np.argsort(horizon_delta)[-5:][::-1].tolist()

    return {
        "delta_mse_vs_baseline": full_metrics["mse"] - baseline_metrics["mse"],
        "delta_rmse_vs_baseline": full_metrics["rmse"] - baseline_metrics["rmse"],
        "delta_extreme_rmse_vs_baseline": full_metrics["extreme_rmse"] - baseline_metrics["extreme_rmse"],
        "win_rate_vs_baseline_by_init": float((init_delta < 0).mean()),
        "win_rate_vs_baseline_by_horizon": float((horizon_delta < 0).mean()),
        "best_horizons": best_horizons,
        "worst_horizons": worst_horizons,
        "horizon_delta_mse": horizon_delta.tolist(),
        "init_delta_mse": init_delta.tolist(),
    }


def write_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    args = parse_args()

    truth, pred = load_results(args.results)
    truth, pred = slice_results(truth, pred, args)
    if args.smoke_mode:
        truth = truth[:1, :1]
        pred = pred[:1, :1]
    full_metrics = compute_summary(
        truth=truth,
        pred=pred,
        extreme_quantile=args.extreme_quantile,
        extreme_source=args.extreme_source,
    )
    full_stats = load_stats(args.stats_json)

    report = {
        "label": args.label,
        "results_path": str(args.results),
        "extreme_quantile": args.extreme_quantile,
        "extreme_source": args.extreme_source,
        "slice": {
            "init_start": args.init_start,
            "init_end": args.init_end,
            "horizon_start": args.horizon_start,
            "horizon_end": args.horizon_end,
        },
        "metrics": full_metrics,
        "compute": full_stats,
    }

    rows = [{
        "label": args.label,
        "mse": full_metrics["mse"],
        "rmse": full_metrics["rmse"],
        "extreme_rmse": full_metrics["extreme_rmse"],
        "extreme_mae": full_metrics["extreme_mae"],
        "avg_step_time_sec": full_stats.get("avg_step_time_sec"),
        "max_memory_mb": full_stats.get("max_memory_mb"),
    }]

    if args.baseline_results is not None:
        base_truth, base_pred = load_results(args.baseline_results)
        base_truth, base_pred = slice_results(base_truth, base_pred, args)
        if args.smoke_mode:
            base_truth = base_truth[:1, :1]
            base_pred = base_pred[:1, :1]
        baseline_metrics = compute_summary(
            truth=base_truth,
            pred=base_pred,
            extreme_quantile=args.extreme_quantile,
            extreme_source=args.extreme_source,
        )
        baseline_stats = load_stats(args.baseline_stats_json)
        comparison = compare_against_baseline(full_metrics, baseline_metrics)
        report["baseline"] = {
            "label": args.baseline_label,
            "results_path": str(args.baseline_results),
            "metrics": baseline_metrics,
            "compute": baseline_stats,
        }
        report["comparison"] = comparison
        rows.append({
            "label": args.baseline_label,
            "mse": baseline_metrics["mse"],
            "rmse": baseline_metrics["rmse"],
            "extreme_rmse": baseline_metrics["extreme_rmse"],
            "extreme_mae": baseline_metrics["extreme_mae"],
            "avg_step_time_sec": baseline_stats.get("avg_step_time_sec"),
            "max_memory_mb": baseline_stats.get("max_memory_mb"),
        })
        rows.append({
            "label": f"{args.label}_minus_{args.baseline_label}",
            "mse": comparison["delta_mse_vs_baseline"],
            "rmse": comparison["delta_rmse_vs_baseline"],
            "extreme_rmse": comparison["delta_extreme_rmse_vs_baseline"],
            "win_rate_vs_baseline_by_init": comparison["win_rate_vs_baseline_by_init"],
            "win_rate_vs_baseline_by_horizon": comparison["win_rate_vs_baseline_by_horizon"],
        })

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    write_csv(args.output_csv, rows)

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
