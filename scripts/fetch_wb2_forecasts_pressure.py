#!/usr/bin/env python3
"""Pull z500 + t850 forecasts from the WB2 GCS bucket and run the same
six-model panel evaluation as fetch_wb2_forecasts.py (which handles u10/msl).

Outputs JSON per window to ``runs/expanded_model_panel/<window>_pressure.json``
plus a combined summary at ``runs/expanded_model_panel/expanded_model_panel_pressure_summary.json``.

The schema mirrors fetch_wb2_forecasts.py so render_latex_tables.py and the
audit driver can consume both surface and pressure-level results without
special casing.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "expanded_model_panel"

ERA5_240x121_ZARR = (
    "gs://weatherbench2/datasets/era5/"
    "1959-2022-6h-240x121_equiangular_with_poles_conservative.zarr"
)
FORECAST_ZARR = {
    "graphcast": (
        "gs://weatherbench2/datasets/graphcast/2020/"
        "date_range_2019-11-16_2021-02-01_12_hours-"
        "240x121_equiangular_with_poles_conservative.zarr"
    ),
    "pangu": (
        "gs://weatherbench2/datasets/pangu/"
        "2018-2022_0012_240x121_equiangular_with_poles_conservative.zarr"
    ),
    "hres": (
        "gs://weatherbench2/datasets/hres/"
        "2016-2022-0012-240x121_equiangular_with_poles_conservative.zarr"
    ),
}

# Pressure-level variables: (zarr_name, level_hPa, short_name)
PRESSURE_VARS = [
    ("geopotential", 500, "z500"),
    ("temperature", 850, "t850"),
]

LEAD_HOURS = 6


@dataclass(frozen=True)
class Window:
    window_id: str
    start: str
    end: str


WINDOWS = [
    Window("wb2_2020_01", "2020-01-01", "2020-01-15"),
    Window("wb2_2020_07", "2020-07-01", "2020-07-15"),
]


def open_zarr(url: str):
    import gcsfs
    import xarray as xr
    fs = gcsfs.GCSFileSystem(token="anon")
    return xr.open_zarr(
        fs.get_mapper(url.replace("gs://", "")),
        chunks=None, decode_timedelta=True,
    )


def pull_truth(window: Window) -> np.ndarray:
    """Return shape (T, C, H, W) for the configured pressure variables."""
    ds = open_zarr(ERA5_240x121_ZARR)
    sub = ds.sel(time=slice(window.start, window.end))
    fields = []
    for vname, level, _ in PRESSURE_VARS:
        v = sub[vname].sel(level=level).values.astype(np.float32)
        # transpose to (T, lat, lon) if needed; ERA5 stores (time, lon, lat)
        if v.shape[-2:] != (121, 240):
            v = v.transpose(0, 2, 1)
        fields.append(v)
    return np.stack(fields, axis=1)  # (T, C, H, W)


def pull_climatology() -> np.ndarray:
    """Per-(channel, lat, lon) mean over 2010-2018 for the same variables."""
    ds = open_zarr(ERA5_240x121_ZARR).sel(time=slice("2010-01-01", "2018-12-31"))
    fields = []
    for vname, level, _ in PRESSURE_VARS:
        v = ds[vname].sel(level=level).mean("time").values.astype(np.float32)
        if v.shape != (121, 240):
            v = v.T
        fields.append(v)
    return np.stack(fields, axis=0)


def pull_forecast(model: str, window: Window) -> tuple[np.ndarray, np.ndarray] | None:
    """Pull lead=6h forecasts for each target time within the window."""
    import pandas as pd
    ds = open_zarr(FORECAST_ZARR[model])
    truth_ds = open_zarr(ERA5_240x121_ZARR).sel(time=slice(window.start, window.end))
    truth_times = pd.to_datetime(truth_ds.time.values)
    target_offset = LEAD_HOURS // 6
    target_times = truth_times[target_offset:]
    pred_dt = pd.to_timedelta(LEAD_HOURS, unit="h")
    init_times = target_times - pred_dt
    available = pd.to_datetime(ds.time.values)
    mask = np.asarray(init_times.isin(available))
    if not mask.any():
        return None
    init_sel = init_times[mask]
    sub = ds.sel(time=init_sel.values, prediction_timedelta=pred_dt)
    fields = []
    for vname, level, _ in PRESSURE_VARS:
        v = sub[vname].sel(level=level).values.astype(np.float32)
        if v.shape[-2:] != (121, 240):
            v = v.transpose(0, 2, 1)
        fields.append(v)
    return np.stack(fields, axis=1), mask


# ----------------------- Metrics (parallel to surface script) ------------- #


def aggregate_rmse(pred, target):
    diff = pred.astype(np.float64) - target.astype(np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def tail_mask(target, quantile=0.9):
    means = target.mean(axis=(0, 2, 3))
    stds = target.std(axis=(0, 2, 3))
    stds = np.where(stds < 1e-6, 1.0, stds)
    sev = np.max(
        np.abs((target - means[None, :, None, None]) / stds[None, :, None, None]),
        axis=1,
    )
    threshold = float(np.quantile(sev, quantile))
    return sev >= threshold


def tail_rmse(pred, target, mask):
    diff = pred.astype(np.float64) - target.astype(np.float64)
    diff_per_t = diff.transpose(0, 2, 3, 1)[mask]
    return float(np.sqrt(np.mean(diff_per_t ** 2)))


def per_channel_rmse(pred, target):
    diff = pred.astype(np.float64) - target.astype(np.float64)
    return [float(np.sqrt(np.mean(diff[:, c] ** 2))) for c in range(diff.shape[1])]


def per_ic_sq_errors(pred, target):
    diff = (pred.astype(np.float64) - target.astype(np.float64)) ** 2
    return diff.reshape(diff.shape[0], -1).mean(axis=1)


def per_ic_tail_sq_errors(pred, target, mask):
    diff = (pred.astype(np.float64) - target.astype(np.float64)) ** 2
    diff_per_t = diff.mean(axis=1)
    out = np.zeros(diff_per_t.shape[0], dtype=np.float64)
    for i in range(diff_per_t.shape[0]):
        sel = diff_per_t[i][mask[i]]
        out[i] = float(sel.mean()) if sel.size else float("nan")
    return out


def evaluate(name, pred, target, mask):
    pcr = per_channel_rmse(pred, target)
    return {
        "model": name,
        "n_forecasts": int(target.shape[0]),
        "aggregate_rmse": aggregate_rmse(pred, target),
        "tail_rmse": tail_rmse(pred, target, mask),
        "per_channel_rmse_z500": pcr[0],
        "per_channel_rmse_t850": pcr[1],
        "per_ic_sq_errors": per_ic_sq_errors(pred, target).tolist(),
        "per_ic_tail_sq_errors": per_ic_tail_sq_errors(pred, target, mask).tolist(),
    }


# ----------------------- Driver ------------------------------------------ #


def run_window(window: Window, climatology: np.ndarray, models: list[str]) -> dict:
    print(f"  truth: {window.window_id} {window.start}..{window.end}", flush=True)
    truth = pull_truth(window)
    target_offset = LEAD_HOURS // 6
    init_field = truth[:-target_offset]
    target = truth[target_offset:]
    mask = tail_mask(target)

    results = []
    results.append(evaluate("persistence", init_field, target, mask))
    blurred = init_field.copy()
    pad = np.pad(blurred, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    accum = np.zeros_like(blurred)
    for dy in range(3):
        for dx in range(3):
            accum += pad[:, :, dy : dy + blurred.shape[2], dx : dx + blurred.shape[3]]
    blurred = accum / 9.0
    results.append(evaluate("blurred_persistence", blurred, target, mask))
    clim_pred = np.broadcast_to(climatology[None, :, :, :], target.shape).copy()
    results.append(evaluate("climatology", clim_pred, target, mask))

    for model in models:
        out = pull_forecast(model, window)
        if out is None:
            print(f"    {model}: no overlap for window", flush=True)
            continue
        pred, m = out
        target_m = target[m]
        sub_mask = tail_mask(target_m)
        results.append(evaluate(model, pred, target_m, sub_mask))
        print(f"    {model}: agg={results[-1]['aggregate_rmse']:.3f}  tail={results[-1]['tail_rmse']:.3f}", flush=True)

    return {
        "window_id": window.window_id,
        "start": window.start,
        "end": window.end,
        "n_truth_steps": int(target.shape[0]),
        "variables": [s for _, _, s in PRESSURE_VARS],
        "models": results,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=RUNS)
    p.add_argument("--models", nargs="*", default=["graphcast", "pangu", "hres"])
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[wb2-pressure] vars={[s for _,_,s in PRESSURE_VARS]}", flush=True)
    print("[wb2-pressure] climatology", flush=True)
    clim = pull_climatology()

    summary = {
        "schema": "expanded_model_panel_pressure/v1",
        "variables": [s for _, _, s in PRESSURE_VARS],
        "windows": [],
    }
    rows = []
    for w in WINDOWS:
        report = run_window(w, clim, args.models)
        out_path = args.out_dir / f"{w.window_id}_pressure.json"
        out_path.write_text(json.dumps(report, indent=2))
        print(f"  wrote {out_path}", flush=True)
        summary["windows"].append({
            "window_id": w.window_id, "start": w.start, "end": w.end,
            "n_truth_steps": report["n_truth_steps"],
            "n_models": len(report["models"]),
        })
        for m in report["models"]:
            rows.append({
                "window_id": w.window_id, "model": m["model"],
                "n_forecasts": m["n_forecasts"],
                "aggregate_rmse": m["aggregate_rmse"],
                "tail_rmse": m["tail_rmse"],
                "per_channel_rmse_z500": m["per_channel_rmse_z500"],
                "per_channel_rmse_t850": m["per_channel_rmse_t850"],
            })
    summary["rows"] = rows
    out_summary = args.out_dir / "expanded_model_panel_pressure_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2))
    print(f"[wb2-pressure] wrote {out_summary}", flush=True)


if __name__ == "__main__":
    main()
