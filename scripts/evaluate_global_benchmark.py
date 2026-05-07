#!/usr/bin/env python3
"""Evaluate global OneForecast predictions on a saved results.h5 file."""

from __future__ import annotations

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
    parser.add_argument("--label", default="official_global", type=str)
    parser.add_argument("--stats-json", type=Path, default=None)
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
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    return parser.parse_args()


def load_results(path: Path):
    with h5py.File(path, "r") as handle:
        truth = handle["ground_truth"][:]
        pred = handle["predicted"][:]
    return truth.astype(np.float64), pred.astype(np.float64)


def load_stats(path: Path | None):
    if path is None or not path.exists():
        return {}
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def compute_summary(truth, pred, extreme_quantile, extreme_source):
    se = np.square(pred - truth)
    ae = np.abs(pred - truth)
    mse = float(se.mean())
    rmse = float(math.sqrt(mse))

    selector_source = ae if extreme_source == "error" else np.abs(truth)
    threshold = float(np.quantile(selector_source, extreme_quantile))
    extreme_mask = selector_source >= threshold
    extreme_mse = float(se[extreme_mask].mean())
    extreme_rmse = float(math.sqrt(extreme_mse))
    extreme_mae = float(ae[extreme_mask].mean())

    return {
        "mse": mse,
        "rmse": rmse,
        "extreme_threshold": threshold,
        "extreme_mse": extreme_mse,
        "extreme_rmse": extreme_rmse,
        "extreme_mae": extreme_mae,
        "extreme_fraction": float(extreme_mask.mean()),
        "per_horizon_mse": se.mean(axis=(0, 2, 3, 4)).tolist(),
        "per_init_mse": se.mean(axis=(1, 2, 3, 4)).tolist(),
        "per_channel_mse": se.mean(axis=(0, 1, 3, 4)).tolist(),
    }


def main():
    args = parse_args()
    truth, pred = load_results(args.results)
    truth = truth[args.init_start:args.init_end, args.horizon_start:args.horizon_end]
    pred = pred[args.init_start:args.init_end, args.horizon_start:args.horizon_end]

    metrics = compute_summary(truth, pred, args.extreme_quantile, args.extreme_source)
    stats = load_stats(args.stats_json)
    report = {
        "label": args.label,
        "results_path": str(args.results),
        "metrics": metrics,
        "compute": stats,
        "extreme_quantile": args.extreme_quantile,
        "extreme_source": args.extreme_source,
        "slice": {
            "init_start": args.init_start,
            "init_end": args.init_end,
            "horizon_start": args.horizon_start,
            "horizon_end": args.horizon_end,
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output_csv, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "label",
                "mse",
                "rmse",
                "extreme_rmse",
                "extreme_mae",
                "avg_step_time_sec",
                "max_memory_mb",
                "num_initial_conditions",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "label": args.label,
                "mse": metrics["mse"],
                "rmse": metrics["rmse"],
                "extreme_rmse": metrics["extreme_rmse"],
                "extreme_mae": metrics["extreme_mae"],
                "avg_step_time_sec": stats.get("avg_step_time_sec"),
                "max_memory_mb": stats.get("max_memory_mb"),
                "num_initial_conditions": stats.get("num_initial_conditions"),
            }
        )

    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
