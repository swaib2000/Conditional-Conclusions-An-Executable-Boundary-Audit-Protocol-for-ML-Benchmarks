#!/usr/bin/env python3
"""Parse a single experiment metrics JSON into a flat CSV row."""

import argparse
import csv
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-json", required=True, type=Path)
    parser.add_argument("--output-csv", type=Path, default=None)
    parser.add_argument("--smoke_mode", action="store_true")
    return parser.parse_args()


def load_row(path: Path):
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    return {
        "exp_id": payload.get("exp_id"),
        "status": payload.get("status"),
        "variant": payload.get("variant"),
        "data_frac": payload.get("data_frac"),
        "seed": payload.get("seed"),
        "split_type": payload.get("split_type"),
        "run_mode": payload.get("run_mode"),
        "mse": payload.get("metrics", {}).get("mse"),
        "rmse": payload.get("metrics", {}).get("rmse"),
        "extreme_error": payload.get("metrics", {}).get("extreme_error"),
        "avg_step_time_sec": payload.get("compute", {}).get("avg_step_time_sec"),
        "max_memory_mb": payload.get("compute", {}).get("max_memory_mb"),
        "best_summary": payload.get("best_summary"),
        "blocker": payload.get("blocker"),
        "metrics_path": str(path),
        "log_path": payload.get("log_path"),
        "updated_at": payload.get("updated_at"),
    }


def write_csv(row, output_csv: Path):
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    write_header = not output_csv.exists() or output_csv.stat().st_size == 0
    with open(output_csv, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def main():
    args = parse_args()
    row = load_row(args.metrics_json)
    if args.output_csv is not None:
        write_csv(row, args.output_csv)
    print(json.dumps(row, sort_keys=True))


if __name__ == "__main__":
    main()
