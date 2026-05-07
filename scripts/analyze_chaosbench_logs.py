#!/usr/bin/env python3
"""Download and analyze a compact set of official ChaosBench evaluation logs.

The goal is not to run the full ChaosBench training or inference stack. Instead,
this script downloads a small public subset of official evaluation CSVs and
computes a metric-sensitivity summary across models and lead times.
"""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from pathlib import Path

import pandas as pd


BASE_URL = "https://huggingface.co/datasets/LEAP/ChaosBench/resolve/main"
LOWER_IS_BETTER = {"rmse", "sdiv", "sres"}
DEFAULT_MODELS = ["climatology", "persistence", "ecmwf", "graphcast", "panguweather", "fourcastnetv2"]
DEFAULT_METRICS = ["rmse", "sdiv", "sres"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--download-dir", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-csv", required=True, type=Path)
    parser.add_argument("--models", nargs="*", default=DEFAULT_MODELS)
    parser.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS)
    return parser.parse_args()


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        return
    with urllib.request.urlopen(url) as response, dest.open("wb") as handle:
        handle.write(response.read())


def download_logs(download_dir: Path, models: list[str], metrics: list[str]) -> dict[str, dict[str, Path]]:
    files: dict[str, dict[str, Path]] = {}
    for model in models:
        files[model] = {}
        for metric in metrics:
            filename = f"{metric}_{model}.csv"
            rel = Path("logs") / model / "eval" / filename
            url = f"{BASE_URL}/{rel.as_posix()}"
            dest = download_dir / rel
            download_file(url, dest)
            files[model][metric] = dest
    return files


def load_tables(files: dict[str, dict[str, Path]], metrics: list[str]) -> dict[str, dict[str, pd.DataFrame]]:
    tables: dict[str, dict[str, pd.DataFrame]] = {}
    for model, metric_paths in files.items():
        tables[model] = {}
        for metric in metrics:
            tables[model][metric] = pd.read_csv(metric_paths[metric])
    return tables


def mean_over_variables(df: pd.DataFrame) -> pd.Series:
    return df.mean(axis=1, numeric_only=True)


def compute_summary(
    tables: dict[str, dict[str, pd.DataFrame]],
    metrics: list[str],
    models: list[str],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    if "climatology" not in tables:
        raise ValueError("Expected climatology logs for normalization.")

    candidate_models = [model for model in models if model != "climatology"]
    num_leads = len(next(iter(tables["climatology"].values())).index)

    lead_rows: list[dict[str, object]] = []
    win_counts = {metric: {model: 0 for model in candidate_models} for metric in metrics}
    divergence_counts = {"rmse_vs_sdiv": 0, "rmse_vs_sres": 0, "sdiv_vs_sres": 0}

    for lead_idx in range(num_leads):
        row: dict[str, object] = {"lead_index": lead_idx + 1}
        winners: dict[str, str] = {}

        for metric in metrics:
            clim_mean = float(mean_over_variables(tables["climatology"][metric]).iloc[lead_idx])
            model_scores: dict[str, float] = {}

            for model in candidate_models:
                model_mean = float(mean_over_variables(tables[model][metric]).iloc[lead_idx])
                if metric in LOWER_IS_BETTER:
                    score = (clim_mean - model_mean) / clim_mean if clim_mean != 0 else 0.0
                else:
                    score = model_mean
                model_scores[model] = score
                row[f"{metric}_{model}_score"] = score
                row[f"{metric}_{model}_raw_mean"] = model_mean

            winner = max(model_scores, key=model_scores.get)
            winners[metric] = winner
            win_counts[metric][winner] += 1
            row[f"{metric}_winner"] = winner

        if winners["rmse"] != winners["sdiv"]:
            divergence_counts["rmse_vs_sdiv"] += 1
            row["rmse_vs_sdiv_diverges"] = True
        else:
            row["rmse_vs_sdiv_diverges"] = False

        if winners["rmse"] != winners["sres"]:
            divergence_counts["rmse_vs_sres"] += 1
            row["rmse_vs_sres_diverges"] = True
        else:
            row["rmse_vs_sres_diverges"] = False

        if winners["sdiv"] != winners["sres"]:
            divergence_counts["sdiv_vs_sres"] += 1
            row["sdiv_vs_sres_diverges"] = True
        else:
            row["sdiv_vs_sres_diverges"] = False

        lead_rows.append(row)

    summary = {
        "experiment": "chaosbench_official_log_metric_sensitivity",
        "models": candidate_models,
        "metrics": metrics,
        "num_leads": num_leads,
        "reference_model": "climatology",
        "win_counts": win_counts,
        "divergence_counts": divergence_counts,
        "divergence_rates": {k: v / num_leads for k, v in divergence_counts.items()},
        "notes": (
            "Scores are based on per-lead means over variables. For lower-is-better metrics "
            "(RMSE, SpecDiv, SpecRes), each model is scored by relative improvement over climatology."
        ),
    }
    return summary, lead_rows


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    args = parse_args()
    args.download_dir.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    files = download_logs(args.download_dir, args.models, args.metrics)
    tables = load_tables(files, args.metrics)
    summary, lead_rows = compute_summary(tables, args.metrics, args.models)

    with args.output_json.open("w") as handle:
        json.dump(summary, handle, indent=2)
    write_csv(args.output_csv, lead_rows)

    print(json.dumps(summary, indent=2))
    print(f"Wrote per-lead table to: {args.output_csv}")


if __name__ == "__main__":
    main()
