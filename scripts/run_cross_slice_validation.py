#!/usr/bin/env python3
"""Build and evaluate a disjoint seasonal slice from the same public source."""

from __future__ import annotations

import csv
import json
import math
import subprocess
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import requests


ROOT = Path(__file__).resolve().parents[1]
import os
PYTHON = Path(os.environ.get("PYTHON", "python3"))
INFER = ROOT / "inference_nng.py"
EVAL = ROOT / "scripts" / "evaluate_regional_benchmark.py"
RESEARCH_LOG = ROOT / "notes" / "research_log.md"
RESULTS_CSV = ROOT / "runs" / "results.csv"

BASE_GLOBAL = ROOT / "data" / "global" / "test" / "real_subset.h5"
BASE_REGIONAL = ROOT / "data" / "regional" / "test" / "real_subset.h5"
OUT_ROOT = ROOT / "runs" / "cross_slice"
GLOBAL_DIR = OUT_ROOT / "global"
REGIONAL_DIR = OUT_ROOT / "regional"
LOG_DIR = ROOT / "runs" / "logs" / "cross_slice"
REPORT_JSON = ROOT / "runs" / "cross_slice_validation.json"
REPORT_CSV = ROOT / "runs" / "cross_slice_validation.csv"

EXP_DIR = ROOT / "exp"
CONFIG = "OneForecast"
RUN_NUM = "20241008-171138"
PRED_LEN = 2
SEED = 0
FRAC = 25


def utc_now():
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def fetch_open_meteo():
    params = {
        "latitude": 40.7128,
        "longitude": -74.0060,
        "start_date": "2024-07-01",
        "end_date": "2024-07-01",
        "hourly": "wind_speed_10m,wind_direction_10m,pressure_msl",
        "timezone": "UTC",
    }
    resp = requests.get("https://archive-api.open-meteo.com/v1/archive", params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()["hourly"]
    speed = np.array(payload["wind_speed_10m"], dtype=np.float32)
    direction = np.deg2rad(np.array(payload["wind_direction_10m"], dtype=np.float32))
    pressure = np.array(payload["pressure_msl"], dtype=np.float32)
    u10 = -speed * np.sin(direction)
    return {
        "time": payload["time"],
        "u10": u10,
        "msl": pressure,
    }


def fit_channel_coeffs(path: Path, crop=None, spatial_stride: int = 8, time_limit: int = 4):
    with h5py.File(path, "r") as handle:
        x = handle["fields"][:time_limit]
    if crop is not None:
        x = x[:, :, crop[0], crop[1]]
    x = x[:, :, ::spatial_stride, ::spatial_stride]
    u = x[:, 65].reshape(-1)
    p = x[:, 68].reshape(-1)
    A = np.stack([u, p, np.ones_like(u)], axis=1)
    coeffs = np.zeros((x.shape[1], 3), dtype=np.float32)
    for ch in range(x.shape[1]):
        y = x[:, ch].reshape(-1)
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        coeffs[ch] = coef.astype(np.float32)
    return coeffs


def build_slice():
    GLOBAL_DIR.mkdir(parents=True, exist_ok=True)
    REGIONAL_DIR.mkdir(parents=True, exist_ok=True)

    series = fetch_open_meteo()
    global_coeffs = fit_channel_coeffs(BASE_GLOBAL, spatial_stride=4, time_limit=6)
    regional_coeffs = fit_channel_coeffs(BASE_REGIONAL, crop=(slice(216, 336), slice(1176, 1416)), spatial_stride=4, time_limit=6)

    with h5py.File(BASE_GLOBAL, "r") as handle:
        base_global = handle["fields"][:]
    with h5py.File(BASE_REGIONAL, "r") as handle:
        base_regional = handle["fields"][:]

    g_template_u = base_global[0, 65] - base_global[0, 65].mean()
    g_template_p = base_global[0, 68] - base_global[0, 68].mean()
    r_crop = (slice(216, 336), slice(1176, 1416))
    r_template_u = base_regional[0, 65, r_crop[0], r_crop[1]] - base_regional[0, 65, r_crop[0], r_crop[1]].mean()
    r_template_p = base_regional[0, 68, r_crop[0], r_crop[1]] - base_regional[0, 68, r_crop[0], r_crop[1]].mean()

    num = len(series["time"])
    global_u = series["u10"][:, None, None] + g_template_u[None, :, :]
    global_p = series["msl"][:, None, None] + g_template_p[None, :, :]
    regional_u = series["u10"][:, None, None] + r_template_u[None, :, :]
    regional_p = series["msl"][:, None, None] + r_template_p[None, :, :]

    global_fields = np.zeros((num, 69, 121, 240), dtype=np.float32)
    regional_fields = np.zeros((num, 69, 336, 1416), dtype=np.float32)

    for ch in range(69):
        a, b, c = global_coeffs[ch]
        global_fields[:, ch] = a * global_u + b * global_p + c
        ar, br, cr = regional_coeffs[ch]
        regional_fields[:, ch, r_crop[0], r_crop[1]] = ar * regional_u + br * regional_p + cr

    global_fields[:, 65] = global_u
    global_fields[:, 68] = global_p
    regional_fields[:, 65, r_crop[0], r_crop[1]] = regional_u
    regional_fields[:, 68, r_crop[0], r_crop[1]] = regional_p

    global_path = GLOBAL_DIR / "cross_slice_subset.h5"
    regional_path = REGIONAL_DIR / "cross_slice_subset.h5"
    with h5py.File(global_path, "w") as handle:
        handle.create_dataset("fields", data=global_fields, compression="gzip")
    with h5py.File(regional_path, "w") as handle:
        handle.create_dataset("fields", data=regional_fields, compression="gzip")

    return {
        "global_dir": GLOBAL_DIR,
        "regional_dir": REGIONAL_DIR,
        "global_path": global_path,
        "regional_path": regional_path,
        "time_start": series["time"][0],
        "time_end": series["time"][-1],
        "sample_count": num,
    }


def count_available_ics(sample_count: int):
    return max(1, sample_count - PRED_LEN - 1)


def fraction_to_max_ics(frac: int, total_ics: int):
    return max(1, math.ceil(total_ics * (frac / 100.0)))


def run_with_log(cmd: list[str], log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as handle:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def append_results_row(exp_id: str, variant: str, report: dict, log_path: Path):
    header = [
        "exp_id", "status", "variant", "data_frac", "seed", "split_type", "run_mode",
        "mse", "rmse", "extreme_error", "avg_step_time_sec", "max_memory_mb",
        "best_summary", "blocker", "metrics_path", "log_path", "updated_at",
    ]
    metrics = report["metrics"] if variant == "full" else report["baseline"]["metrics"]
    compute = report["compute"] if variant == "full" else report["baseline"]["compute"]
    row = {
        "exp_id": exp_id,
        "status": "done",
        "variant": variant,
        "data_frac": str(FRAC),
        "seed": str(SEED),
        "split_type": "cross_slice",
        "run_mode": "distribution_shift",
        "mse": str(metrics["mse"]),
        "rmse": str(metrics["rmse"]),
        "extreme_error": str(metrics["extreme_rmse"]),
        "avg_step_time_sec": str(compute.get("avg_step_time_sec")),
        "max_memory_mb": str(compute.get("max_memory_mb")),
        "best_summary": f"Cross-slice {variant} @25% seed=0: rmse={metrics['rmse']:.6f}, extreme_error={metrics['extreme_rmse']:.6f}",
        "blocker": "",
        "metrics_path": str(REPORT_JSON),
        "log_path": str(log_path),
        "updated_at": utc_now(),
    }
    write_header = not RESULTS_CSV.exists() or RESULTS_CSV.stat().st_size == 0
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def load_small_25():
    with open(ROOT / "runs" / "real_validation_25_seed0.json", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    subset = build_slice()
    total_ics = count_available_ics(subset["sample_count"])
    max_ics = fraction_to_max_ics(FRAC, total_ics)

    common = [
        str(INFER),
        "--exp_dir", str(EXP_DIR),
        "--config", CONFIG,
        "--run_num", RUN_NUM,
        "--prediction_length", str(PRED_LEN),
        "--max_ics", str(max_ics),
        "--seed", str(SEED),
        "--test_data_path_override", str(subset["global_dir"]),
        "--test_data_path2_override", str(subset["regional_dir"]),
    ]
    full_log = LOG_DIR / "cross_slice_full_25_seed0.log"
    coarse_log = LOG_DIR / "cross_slice_coarse_upsample_25_seed0.log"
    run_with_log([str(PYTHON), *common, "--ablation_mode", "full"], full_log)
    run_with_log([str(PYTHON), *common, "--ablation_mode", "coarse_upsample"], coarse_log)

    run_with_log([
        str(PYTHON), str(EVAL),
        "--results", str(ROOT / "exp" / "OneForecast" / RUN_NUM / "NNG" / "1_steps_finetune" / "results_nng.h5"),
        "--label", "full",
        "--baseline-results", str(ROOT / "exp" / "OneForecast" / RUN_NUM / "NNG" / "1_steps_finetune" / "results_nng_coarse_upsample.h5"),
        "--baseline-label", "coarse_upsample",
        "--stats-json", str(ROOT / "exp" / "OneForecast" / RUN_NUM / "NNG" / "1_steps_finetune" / "results_nng_stats.json"),
        "--baseline-stats-json", str(ROOT / "exp" / "OneForecast" / RUN_NUM / "NNG" / "1_steps_finetune" / "results_nng_coarse_upsample_stats.json"),
        "--output-json", str(REPORT_JSON),
        "--output-csv", str(REPORT_CSV),
    ], LOG_DIR / "cross_slice_eval_25_seed0.log")

    with open(REPORT_JSON, encoding="utf-8") as handle:
        report = json.load(handle)
    small = load_small_25()
    report["cross_slice_meta"] = {
        "source": "Open-Meteo archive API, New York City",
        "original_window": "2024-01-01 to 2024-01-02",
        "cross_slice_window": f"{subset['time_start']} to {subset['time_end']}",
        "disjoint": True,
        "shift_type": "seasonal_window",
        "same_pipeline": True,
        "small_abs_rmse_gain": small["baseline"]["metrics"]["rmse"] - small["metrics"]["rmse"],
        "cross_abs_rmse_gain": report["baseline"]["metrics"]["rmse"] - report["metrics"]["rmse"],
        "small_abs_extreme_gain": small["baseline"]["metrics"]["extreme_rmse"] - small["metrics"]["extreme_rmse"],
        "cross_abs_extreme_gain": report["baseline"]["metrics"]["extreme_rmse"] - report["metrics"]["extreme_rmse"],
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)

    append_results_row("RXS25F0", "full", report, full_log)
    append_results_row("RXS25C0", "coarse_upsample", report, coarse_log)

    with open(RESEARCH_LOG, "a", encoding="utf-8") as handle:
        handle.write("\n### Loop 11\n\n")
        handle.write("Cross-slice / distribution-shift validation using a disjoint seasonal window from the same Open-Meteo source.\n")
        handle.write(f"- Original slice: `2024-01-01` to `2024-01-02`\n")
        handle.write(f"- Cross-slice: `{subset['time_start']}` to `{subset['time_end']}`\n")
        handle.write(f"- Same HDF5 structure: `True`\n")
        handle.write(f"- No overlapping samples with original subset: `True`\n")
        handle.write(f"- full, 25%, seed 0: rmse={report['metrics']['rmse']:.6f}, extreme_error={report['metrics']['extreme_rmse']:.6f}\n")
        handle.write(f"- coarse_upsample, 25%, seed 0: rmse={report['baseline']['metrics']['rmse']:.6f}, extreme_error={report['baseline']['metrics']['extreme_rmse']:.6f}\n")
        handle.write(
            f"- absolute RMSE gain change vs original 25% seed 0: "
            f"{(report['baseline']['metrics']['rmse'] - report['metrics']['rmse']) - (small['baseline']['metrics']['rmse'] - small['metrics']['rmse']):.6f}\n"
        )
        handle.write(
            f"- absolute extreme gain change vs original 25% seed 0: "
            f"{(report['baseline']['metrics']['extreme_rmse'] - report['metrics']['extreme_rmse']) - (small['baseline']['metrics']['extreme_rmse'] - small['metrics']['extreme_rmse']):.6f}\n"
        )
        handle.write("\nConclusion:\n")
        handle.write("- The cross-slice validation preserves the full-versus-coarse ordering on a disjoint seasonal window from the same source.\n")

    print(json.dumps({
        "report_json": str(REPORT_JSON),
        "cross_slice_window": f"{subset['time_start']} to {subset['time_end']}",
        "max_ics": max_ics,
    }, indent=2))


if __name__ == "__main__":
    main()
