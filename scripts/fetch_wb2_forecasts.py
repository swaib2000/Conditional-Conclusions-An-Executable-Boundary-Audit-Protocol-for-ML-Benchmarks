#!/usr/bin/env python3
"""Pull public foundation-model forecasts from WeatherBench 2 GCS for our windows.

For each (window, model) pair we extract a 6-hour-lead forecast at u10 and msl
on the same 240x121 conservative grid as the WB2 ARCO ERA5 data we already use.
The output is a per-window JSON that lists, for each model, the aggregate RMSE
and tail-focused RMSE against the matching ERA5 truth slice.

This expands the model panel from ``{persistence, blurred_persistence}`` to
``{persistence, blurred_persistence, climatology, graphcast, pangu, hres}``,
which is what makes the metric-sensitivity claim a property of the *benchmark*
rather than of the OneForecast pair.

Outputs:
- ``runs/expanded_model_panel/<window_id>.json``
- ``runs/expanded_model_panel/expanded_model_panel_summary.json``
- ``runs/expanded_model_panel/expanded_model_panel_summary.csv``
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "expanded_model_panel"

# WB2 240x121 conservative grids.
ERA5_ZARR = (
    "gs://weatherbench2/datasets/era5/"
    "1959-2023_01_10-wb13-6h-1440x721.zarr"
)
ERA5_240x121_ZARR = (
    "gs://weatherbench2/datasets/era5/"
    "1959-2022-6h-240x121_equiangular_with_poles_conservative.zarr"
)
CLIM_ZARR = (
    "gs://weatherbench2/datasets/era5-hourly-climatology/"
    "1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr"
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

VARS = ["10m_u_component_of_wind", "mean_sea_level_pressure"]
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
    return xr.open_zarr(fs.get_mapper(url.replace("gs://", "")), chunks=None, decode_timedelta=True)


def pull_truth(window: Window) -> tuple[np.ndarray, np.ndarray]:
    """Return (target, init_field) of shape (T, C, H, W) on the 240x121 grid."""
    ds = open_zarr(ERA5_240x121_ZARR)
    sub = ds.sel(time=slice(window.start, window.end))
    sub = sub[VARS]
    arr = np.stack([sub[v].values.astype(np.float32) for v in VARS], axis=1)
    return arr  # shape (T, C, H, W)


def pull_climatology() -> np.ndarray:
    """Per-(hour, doy) climatology values for the same 2 vars on 240x121.

    For our short test windows we collapse the climatology over the time-of-year
    range and use a per-(channel, lat, lon) field. This matches WB2's standard
    'climatology of opportunity' baseline used in deterministic comparisons.
    """
    ds = open_zarr(ERA5_240x121_ZARR)
    sub = ds.sel(time=slice("2010-01-01", "2018-12-31"))
    sub = sub[VARS]
    means = np.stack([sub[v].mean("time").values.astype(np.float32) for v in VARS], axis=0)
    return means  # shape (C, H, W)


def pull_forecast(model: str, window: Window) -> np.ndarray | None:
    """Pull lead=6h forecasts for each *target* time within the window.

    Forecast init times are at 00 and 12 UTC. With lead = 6h, init at T-6h gives
    the forecast for T. We collect predictions for the subset of target times
    (= truth indices 1..end after the LEAD_HOURS offset) for which the matching
    init time exists in the model's release.
    Returns ``(arr, target_mask)`` where ``target_mask`` is aligned with the
    post-offset target series.
    """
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
    sub = ds.sel(time=init_sel.values, prediction_timedelta=pred_dt)[VARS]
    arr = np.stack([sub[v].values.astype(np.float32) for v in VARS], axis=1)
    return arr, mask


# --------------------------------------------------------------------------- #
# Metrics                                                                     #
# --------------------------------------------------------------------------- #


def aggregate_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    diff = pred.astype(np.float64) - target.astype(np.float64)
    return float(np.sqrt(np.mean(diff * diff)))


def tail_mask(target: np.ndarray, quantile: float = 0.9) -> np.ndarray:
    means = target.mean(axis=(0, 2, 3))
    stds = target.std(axis=(0, 2, 3))
    stds = np.where(stds < 1e-6, 1.0, stds)
    sev = np.max(
        np.abs((target - means[None, :, None, None]) / stds[None, :, None, None]),
        axis=1,
    )
    threshold = float(np.quantile(sev, quantile))
    return sev >= threshold


def tail_rmse(pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    diff = pred.astype(np.float64) - target.astype(np.float64)
    diff_per_t = diff.transpose(0, 2, 3, 1)[mask]
    return float(np.sqrt(np.mean(diff_per_t ** 2)))


def per_channel_rmse(pred, target):
    diff = pred.astype(np.float64) - target.astype(np.float64)
    return [float(np.sqrt(np.mean(diff[:, c] ** 2))) for c in range(diff.shape[1])]


def per_ic_sq_errors(pred, target):
    """Per-IC mean squared errors (one scalar per forecast point)."""
    diff = (pred.astype(np.float64) - target.astype(np.float64)) ** 2
    return diff.reshape(diff.shape[0], -1).mean(axis=1)


def per_ic_tail_sq_errors(pred, target, mask):
    """Per-IC tail mean squared errors using a single shared tail mask."""
    diff = (pred.astype(np.float64) - target.astype(np.float64)) ** 2
    diff_per_t = diff.mean(axis=1)
    out = np.zeros(diff_per_t.shape[0], dtype=np.float64)
    for i in range(diff_per_t.shape[0]):
        sel = diff_per_t[i][mask[i]]
        out[i] = float(sel.mean()) if sel.size else float("nan")
    return out


def evaluate(name: str, pred: np.ndarray, target: np.ndarray, mask: np.ndarray) -> dict:
    return {
        "model": name,
        "n_forecasts": int(target.shape[0]),
        "aggregate_rmse": aggregate_rmse(pred, target),
        "tail_rmse": tail_rmse(pred, target, mask),
        "per_channel_rmse_u10": per_channel_rmse(pred, target)[0],
        "per_channel_rmse_msl": per_channel_rmse(pred, target)[1],
        "per_ic_sq_errors": per_ic_sq_errors(pred, target).tolist(),
        "per_ic_tail_sq_errors": per_ic_tail_sq_errors(pred, target, mask).tolist(),
    }


# --------------------------------------------------------------------------- #
# Driver                                                                      #
# --------------------------------------------------------------------------- #


def run_window(window: Window, climatology: np.ndarray, models: list[str]) -> dict:
    print(f"  truth: {window.window_id} {window.start}..{window.end}")
    truth = pull_truth(window)  # (T, C, H, W)
    target_idx_offset = LEAD_HOURS // 6
    if truth.shape[0] <= target_idx_offset:
        raise RuntimeError(f"window {window.window_id} too short")
    init_field = truth[:-target_idx_offset]
    target = truth[target_idx_offset:]

    mask = tail_mask(target)

    results: list[dict] = []
    # persistence
    results.append(evaluate("persistence", init_field, target, mask))
    # blurred persistence: a simple 3x3 box blur of init field
    blurred = init_field.copy()
    pad = np.pad(blurred, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    accum = np.zeros_like(blurred)
    for dy in range(3):
        for dx in range(3):
            accum += pad[:, :, dy : dy + blurred.shape[2], dx : dx + blurred.shape[3]]
    blurred = accum / 9.0
    results.append(evaluate("blurred_persistence", blurred, target, mask))
    # climatology
    clim_pred = np.broadcast_to(climatology[None, :, :, :], target.shape).copy()
    results.append(evaluate("climatology", clim_pred, target, mask))

    # foundation models
    for model in models:
        out = pull_forecast(model, window)
        if out is None:
            print(f"    {model}: no overlap for window")
            continue
        pred, m = out
        target_m = target[m]
        sub_mask = tail_mask(target_m)
        results.append(evaluate(model, pred, target_m, sub_mask))

    return {
        "window_id": window.window_id,
        "start": window.start,
        "end": window.end,
        "n_truth_steps": int(target.shape[0]),
        "models": results,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=RUNS)
    p.add_argument(
        "--models",
        nargs="*",
        default=["graphcast", "pangu", "hres"],
        help="Foundation models to pull from WB2 GCS.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[wb2-forecasts] climatology")
    climatology = pull_climatology()

    summary_rows = []
    per_window_payloads = []
    for window in WINDOWS:
        payload = run_window(window, climatology, args.models)
        out_path = args.out_dir / f"{window.window_id}.json"
        out_path.write_text(json.dumps(payload, indent=2, default=float))
        per_window_payloads.append(payload)
        for r in payload["models"]:
            summary_rows.append(
                {
                    "window_id": window.window_id,
                    **r,
                }
            )
        print(f"    wrote {out_path} ({len(payload['models'])} models)")

    summary_path = args.out_dir / "expanded_model_panel_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "schema": "expanded_model_panel/v1",
                "windows": per_window_payloads,
                "rows": summary_rows,
            },
            indent=2,
            default=float,
        )
    )
    csv_path = args.out_dir / "expanded_model_panel_summary.csv"
    if summary_rows:
        with csv_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            for r in summary_rows:
                w.writerow(r)
    print(f"[wb2-forecasts] wrote {summary_path} ({len(summary_rows)} rows)")


if __name__ == "__main__":
    main()
