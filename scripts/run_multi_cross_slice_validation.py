#!/usr/bin/env python3
"""Run multiple deterministic cross-slice validations across seasons/locations."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import requests


ROOT = Path(__file__).resolve().parents[1]
PYTHON = Path(os.environ.get("PYTHON", "python3"))
INFER = ROOT / "inference_nng.py"
EVAL = ROOT / "scripts" / "evaluate_regional_benchmark.py"

BASE_GLOBAL = ROOT / "data" / "global" / "test" / "real_subset.h5"
BASE_REGIONAL = ROOT / "data" / "regional" / "test" / "real_subset.h5"
OUT_ROOT = ROOT / "runs" / "cross_slice_multi"
LOG_DIR = ROOT / "runs" / "logs" / "cross_slice_multi"
REPORT_JSON = ROOT / "runs" / "cross_slice_multi_validation.json"
REPORT_CSV = ROOT / "runs" / "cross_slice_multi_validation.csv"
RESEARCH_LOG = ROOT / "notes" / "research_log.md"

EXP_DIR = ROOT / "exp"
CONFIG = "OneForecast"
RUN_NUM = "20241008-171138"
PRED_LEN = 2
SEED = 0
FRAC = 25
GLOBAL_CKPT = ROOT / "runs" / "official_global_assets" / "best_ckpt.tar"
REGIONAL_CKPT = ROOT / "exp" / "OneForecast" / RUN_NUM / "NNG" / "1_steps_finetune" / "training_checkpoints" / "best_ckpt.tar"
GLOBAL_MEAN = ROOT / "runs" / "official_global_assets" / "mean.npy"
GLOBAL_STD = ROOT / "runs" / "official_global_assets" / "std.npy"


@dataclass(frozen=True)
class SliceSpec:
    slice_id: str
    location: str
    latitude: float
    longitude: float
    date: str
    season: str


SLICE_SPECS = [
    SliceSpec("nyc_winter", "New York City", 40.7128, -74.0060, "2024-01-15", "winter"),
    SliceSpec("nyc_spring", "New York City", 40.7128, -74.0060, "2024-04-15", "spring"),
    SliceSpec("nyc_summer", "New York City", 40.7128, -74.0060, "2024-07-01", "summer"),
    SliceSpec("nyc_autumn", "New York City", 40.7128, -74.0060, "2024-10-15", "autumn"),
    SliceSpec("miami_summer", "Miami", 25.7617, -80.1918, "2024-07-01", "summer"),
    SliceSpec("denver_winter", "Denver", 39.7392, -104.9903, "2024-01-15", "winter"),
    SliceSpec("seattle_autumn", "Seattle", 47.6062, -122.3321, "2024-10-15", "autumn"),
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-slices", type=int, default=None)
    parser.add_argument("--reuse-existing", action="store_true")
    return parser.parse_args()


def utc_now():
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def fetch_open_meteo(spec: SliceSpec):
    params = {
        "latitude": spec.latitude,
        "longitude": spec.longitude,
        "start_date": spec.date,
        "end_date": spec.date,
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
    return {"time": payload["time"], "u10": u10, "msl": pressure}


def fit_channel_coeffs(path: Path, crop=None, spatial_stride: int = 4, time_limit: int = 6):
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


def build_slice(spec: SliceSpec):
    global_dir = OUT_ROOT / spec.slice_id / "global"
    regional_dir = OUT_ROOT / spec.slice_id / "regional"
    global_dir.mkdir(parents=True, exist_ok=True)
    regional_dir.mkdir(parents=True, exist_ok=True)

    series = fetch_open_meteo(spec)
    r_crop = (slice(216, 336), slice(1176, 1416))
    global_coeffs = fit_channel_coeffs(BASE_GLOBAL)
    regional_coeffs = fit_channel_coeffs(BASE_REGIONAL, crop=r_crop)

    with h5py.File(BASE_GLOBAL, "r") as handle:
        base_global = handle["fields"][:]
    with h5py.File(BASE_REGIONAL, "r") as handle:
        base_regional = handle["fields"][:]

    g_template_u = base_global[0, 65] - base_global[0, 65].mean()
    g_template_p = base_global[0, 68] - base_global[0, 68].mean()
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

    global_path = global_dir / "cross_slice_subset.h5"
    regional_path = regional_dir / "cross_slice_subset.h5"
    with h5py.File(global_path, "w") as handle:
        handle.create_dataset("fields", data=global_fields, compression="gzip")
    with h5py.File(regional_path, "w") as handle:
        handle.create_dataset("fields", data=regional_fields, compression="gzip")

    return {
        "global_dir": global_dir,
        "regional_dir": regional_dir,
        "global_path": global_path,
        "regional_path": regional_path,
        "time_start": series["time"][0],
        "time_end": series["time"][-1],
        "sample_count": num,
    }


def fraction_to_max_ics(sample_count: int):
    total_ics = max(1, sample_count - PRED_LEN - 1)
    return max(1, math.ceil(total_ics * (FRAC / 100.0)))


def run_with_log(cmd: list[str], log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("DGLBACKEND", "pytorch")
    env.setdefault("DGL_SKIP_GRAPHBOLT", "1")
    cuda_lib = "${NVIDIA_CUDA_NVRTC_LIB:-}"
    runtime_lib = "${NVIDIA_CUDA_RUNTIME_LIB:-}"
    env["LD_LIBRARY_PATH"] = f"{cuda_lib}:{runtime_lib}:{env.get('LD_LIBRARY_PATH', '')}"
    with open(log_path, "w", encoding="utf-8") as handle:
        proc = subprocess.run(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def evaluate_slice(spec: SliceSpec, subset: dict, max_ics: int, reuse_existing: bool):
    finetune_dir = f"cross_slice_multi/{spec.slice_id}"
    result_dir = ROOT / "exp" / "OneForecast" / RUN_NUM / finetune_dir / "NNG" / "1_steps_finetune"
    full_results = result_dir / "results_nng.h5"
    coarse_results = result_dir / "results_nng_coarse_upsample.h5"
    full_stats = result_dir / "results_nng_stats.json"
    coarse_stats = result_dir / "results_nng_coarse_upsample_stats.json"

    common = [
        str(INFER),
        "--exp_dir", str(EXP_DIR),
        "--config", CONFIG,
        "--run_num", RUN_NUM,
        "--finetune_dir", finetune_dir,
        "--prediction_length", str(PRED_LEN),
        "--max_ics", str(max_ics),
        "--seed", str(SEED),
        "--test_data_path_override", str(subset["global_dir"]),
        "--test_data_path2_override", str(subset["regional_dir"]),
        "--checkpoint_path_override", str(GLOBAL_CKPT),
        "--checkpoint_path2_override", str(REGIONAL_CKPT),
        "--global_means_path_override", str(GLOBAL_MEAN),
        "--global_stds_path_override", str(GLOBAL_STD),
    ]
    if not reuse_existing or not full_results.exists():
        run_with_log([str(PYTHON), *common, "--ablation_mode", "full"], LOG_DIR / f"{spec.slice_id}_full.log")
    if not reuse_existing or not coarse_results.exists():
        run_with_log([str(PYTHON), *common, "--ablation_mode", "coarse_upsample"], LOG_DIR / f"{spec.slice_id}_coarse_upsample.log")

    out_json = OUT_ROOT / spec.slice_id / "comparison.json"
    out_csv = OUT_ROOT / spec.slice_id / "comparison.csv"
    run_with_log([
        str(PYTHON), str(EVAL),
        "--results", str(full_results),
        "--label", "full",
        "--baseline-results", str(coarse_results),
        "--baseline-label", "coarse_upsample",
        "--stats-json", str(full_stats),
        "--baseline-stats-json", str(coarse_stats),
        "--output-json", str(out_json),
        "--output-csv", str(out_csv),
    ], LOG_DIR / f"{spec.slice_id}_eval.log")

    report = json.loads(out_json.read_text(encoding="utf-8"))
    full = report["metrics"]
    coarse = report["baseline"]["metrics"]
    comp = report["comparison"]
    return {
        "slice_id": spec.slice_id,
        "location": spec.location,
        "season": spec.season,
        "date": spec.date,
        "time_start": subset["time_start"],
        "time_end": subset["time_end"],
        "max_ics": max_ics,
        "full_rmse": full["rmse"],
        "coarse_rmse": coarse["rmse"],
        "delta_rmse_full_minus_coarse": comp["delta_rmse_vs_baseline"],
        "full_extreme_rmse": full["extreme_rmse"],
        "coarse_extreme_rmse": coarse["extreme_rmse"],
        "delta_extreme_rmse_full_minus_coarse": comp["delta_extreme_rmse_vs_baseline"],
        "full_better_rmse": comp["delta_rmse_vs_baseline"] < 0,
        "full_better_extreme": comp["delta_extreme_rmse_vs_baseline"] < 0,
        "comparison_json": str(out_json.relative_to(ROOT)),
    }


def write_outputs(rows: list[dict]):
    summary = {
        "created_at": utc_now(),
        "fraction": FRAC,
        "seed": SEED,
        "prediction_length": PRED_LEN,
        "num_slices": len(rows),
        "full_better_rmse_count": sum(bool(r["full_better_rmse"]) for r in rows),
        "full_better_extreme_count": sum(bool(r["full_better_extreme"]) for r in rows),
        "full_better_both_count": sum(bool(r["full_better_rmse"] and r["full_better_extreme"]) for r in rows),
        "rows": rows,
    }
    REPORT_JSON.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    with REPORT_CSV.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with RESEARCH_LOG.open("a", encoding="utf-8") as handle:
        handle.write("\n## 2026-05-01: Multi-slice cross-slice validation\n\n")
        handle.write(f"Ran `{len(rows)}` deterministic cross-slice validations at `{FRAC}%`, seed `{SEED}`.\n\n")
        handle.write(f"- full better on aggregate RMSE: `{summary['full_better_rmse_count']}/{len(rows)}`\n")
        handle.write(f"- full better on extreme-event RMSE: `{summary['full_better_extreme_count']}/{len(rows)}`\n")
        handle.write(f"- full better on both metrics: `{summary['full_better_both_count']}/{len(rows)}`\n\n")
        for row in rows:
            handle.write(
                f"- `{row['slice_id']}`: delta RMSE `{row['delta_rmse_full_minus_coarse']:.6f}`, "
                f"delta extreme `{row['delta_extreme_rmse_full_minus_coarse']:.6f}`\n"
            )


def main():
    args = parse_args()
    specs = SLICE_SPECS[: args.max_slices] if args.max_slices else SLICE_SPECS
    rows = []
    for spec in specs:
        subset = build_slice(spec)
        max_ics = fraction_to_max_ics(subset["sample_count"])
        rows.append(evaluate_slice(spec, subset, max_ics, args.reuse_existing))
        print(json.dumps(rows[-1], indent=2, sort_keys=True))
    write_outputs(rows)
    print(json.dumps({"report_json": str(REPORT_JSON), "report_csv": str(REPORT_CSV)}, indent=2))


if __name__ == "__main__":
    main()
