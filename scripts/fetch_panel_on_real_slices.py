#!/usr/bin/env python3
"""Run the 6-model panel on each of the 7 real ERA5 local slices.

For every slice (city, season) already used by ``fetch_era5_real_slices.py``,
pull GraphCast / Pangu / HRES forecasts at lead = 6h, crop them to the same
121x240 local window, and add climatology + persistence + blurred-persistence
baselines computed locally. The result is a 6-model panel *per slice*, so we
can ask: do any of the seven local slices show a metric-sensitive ranking flip
when the panel includes foundation models?

This is the experiment that closes the loop between the global-no-flip
evidence in ``runs/expanded_model_panel/`` and the local-flip evidence in
``runs/era5_real_slices/``.

Output:
- ``runs/expanded_model_panel_local/<slice_id>.json``
- ``runs/expanded_model_panel_local/expanded_panel_local_summary.json``
- ``runs/expanded_model_panel_local/expanded_panel_local_summary.csv``
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "expanded_model_panel_local"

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
VARS = ["10m_u_component_of_wind", "mean_sea_level_pressure"]
LEAD_HOURS = 6
WINDOW_LAT = 121
WINDOW_LON = 240
LOCAL_LAT = 41   # ~10 deg around centre on a 0.75 deg grid (240x121)
LOCAL_LON = 81   # ~30 deg E-W


@dataclass(frozen=True)
class SliceSpec:
    slice_id: str
    location: str
    latitude: float
    longitude: float
    start: str
    end: str
    season: str


SLICES = [
    SliceSpec("nyc_winter_real", "New York City", 40.7128, -74.0060, "2020-01-15", "2020-01-29", "winter"),
    SliceSpec("nyc_spring_real", "New York City", 40.7128, -74.0060, "2020-04-15", "2020-04-29", "spring"),
    SliceSpec("nyc_summer_real", "New York City", 40.7128, -74.0060, "2020-07-01", "2020-07-15", "summer"),
    SliceSpec("nyc_autumn_real", "New York City", 40.7128, -74.0060, "2020-10-15", "2020-10-29", "autumn"),
    SliceSpec("miami_summer_real", "Miami", 25.7617, -80.1918, "2020-07-01", "2020-07-15", "summer"),
    SliceSpec("denver_winter_real", "Denver", 39.7392, -104.9903, "2020-01-15", "2020-01-29", "winter"),
    SliceSpec("seattle_autumn_real", "Seattle", 47.6062, -122.3321, "2020-10-15", "2020-10-29", "autumn"),
]


def open_zarr(url: str):
    import gcsfs
    import xarray as xr
    fs = gcsfs.GCSFileSystem(token="anon")
    return xr.open_zarr(fs.get_mapper(url.replace("gs://", "")), chunks=None, decode_timedelta=True)


def local_indices(ds, lat_center: float, lon_center: float) -> tuple[slice, np.ndarray]:
    """Return (lat_slice, lon_indices) for a contiguous box centered on the point."""
    lats = ds.latitude.values
    lons = ds.longitude.values
    lat_idx = int(np.argmin(np.abs(lats - lat_center)))
    lon_idx = int(np.argmin(np.abs(lons - (lon_center % 360.0))))
    half_lat = LOCAL_LAT // 2
    half_lon = LOCAL_LON // 2
    lat_start = max(0, min(len(lats) - LOCAL_LAT, lat_idx - half_lat))
    lat_slice = slice(lat_start, lat_start + LOCAL_LAT)
    lon_indices = (np.arange(LOCAL_LON) + lon_idx - half_lon) % len(lons)
    return lat_slice, lon_indices


def crop(ds, lat_slice: slice, lon_indices: np.ndarray):
    import xarray as xr
    sub = ds.isel(latitude=lat_slice)
    sub = sub.isel(longitude=xr.DataArray(lon_indices, dims=["longitude"]))
    return sub


def truth_for_slice(spec: SliceSpec) -> tuple[np.ndarray, "pd.DatetimeIndex", slice, np.ndarray]:
    import pandas as pd
    ds = open_zarr(ERA5_240x121_ZARR)
    lat_slice, lon_indices = local_indices(ds, spec.latitude, spec.longitude)
    sub = crop(ds, lat_slice, lon_indices).sel(time=slice(spec.start, spec.end))[VARS]
    arr = np.stack([sub[v].values.astype(np.float32) for v in VARS], axis=1)
    times = pd.to_datetime(sub.time.values)
    return arr, times, lat_slice, lon_indices


def climatology_for(lat_slice: slice, lon_indices: np.ndarray) -> np.ndarray:
    ds = open_zarr(ERA5_240x121_ZARR).sel(time=slice("2010-01-01", "2018-12-31"))[VARS]
    sub = crop(ds, lat_slice, lon_indices)
    return np.stack([sub[v].mean("time").values.astype(np.float32) for v in VARS], axis=0)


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
    return sev >= float(np.quantile(sev, quantile))


def tail_rmse(pred, target, mask) -> float:
    diff = pred.astype(np.float64) - target.astype(np.float64)
    masked = diff.transpose(0, 2, 3, 1)[mask]
    return float(np.sqrt(np.mean(masked ** 2)))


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


def evaluate(name: str, pred, target, mask) -> dict:
    return {
        "model": name,
        "n_forecasts": int(target.shape[0]),
        "aggregate_rmse": aggregate_rmse(pred, target),
        "tail_rmse": tail_rmse(pred, target, mask),
        "per_ic_sq_errors": per_ic_sq_errors(pred, target).tolist(),
        "per_ic_tail_sq_errors": per_ic_tail_sq_errors(pred, target, mask).tolist(),
    }


def pull_forecast(model: str, init_times, lat_slice: slice, lon_indices: np.ndarray):
    import pandas as pd
    ds = open_zarr(FORECAST_ZARR[model])
    pred_dt = pd.to_timedelta(LEAD_HOURS, unit="h")
    available = pd.to_datetime(ds.time.values)
    mask = np.asarray(init_times.isin(available))
    if not mask.any():
        return None
    init_sel = init_times[mask]
    sub = ds.sel(time=init_sel.values, prediction_timedelta=pred_dt)[VARS]
    sub = crop(sub, lat_slice, lon_indices)
    arr = np.stack([sub[v].values.astype(np.float32) for v in VARS], axis=1)
    return arr, mask


def run_slice(spec: SliceSpec, models: list[str]) -> dict:
    print(f"  slice {spec.slice_id} {spec.start}..{spec.end} @ ({spec.latitude},{spec.longitude})")
    truth, truth_times, lat_slice, lon_indices = truth_for_slice(spec)
    target_offset = LEAD_HOURS // 6
    init_field = truth[:-target_offset]
    target = truth[target_offset:]
    target_times = truth_times[target_offset:]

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

    clim = climatology_for(lat_slice, lon_indices)
    clim_pred = np.broadcast_to(clim[None, :, :, :], target.shape).copy()
    results.append(evaluate("climatology", clim_pred, target, mask))

    init_for_models = target_times - np.timedelta64(LEAD_HOURS, "h")
    for m in models:
        out = pull_forecast(m, init_for_models, lat_slice, lon_indices)
        if out is None:
            print(f"    {m}: no overlap")
            continue
        pred, m_mask = out
        target_m = target[m_mask]
        sub_mask = tail_mask(target_m)
        results.append(evaluate(m, pred, target_m, sub_mask))

    # ranking summary
    by_metric = {"aggregate_rmse": None, "tail_rmse": None}
    for metric in by_metric:
        sorted_models = sorted(results, key=lambda r: r[metric])
        by_metric[metric] = sorted_models[0]["model"]
    flip = by_metric["aggregate_rmse"] != by_metric["tail_rmse"]
    return {
        "slice_id": spec.slice_id,
        "location": spec.location,
        "season": spec.season,
        "start": spec.start,
        "end": spec.end,
        "n_truth_steps": int(target.shape[0]),
        "models": results,
        "winner_aggregate": by_metric["aggregate_rmse"],
        "winner_tail": by_metric["tail_rmse"],
        "metric_flip": bool(flip),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=RUNS)
    p.add_argument("--models", nargs="*", default=["graphcast", "pangu", "hres"])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    payloads = []
    summary_rows = []
    for spec in SLICES:
        payload = run_slice(spec, args.models)
        out = args.out_dir / f"{spec.slice_id}.json"
        out.write_text(json.dumps(payload, indent=2, default=float))
        payloads.append(payload)
        for r in payload["models"]:
            summary_rows.append(
                {
                    "slice_id": spec.slice_id,
                    "location": spec.location,
                    "season": spec.season,
                    "winner_aggregate": payload["winner_aggregate"],
                    "winner_tail": payload["winner_tail"],
                    "metric_flip": payload["metric_flip"],
                    **r,
                }
            )
        print(
            f"    winners: agg={payload['winner_aggregate']} tail={payload['winner_tail']} "
            f"flip={payload['metric_flip']}"
        )

    summary = {
        "schema": "expanded_panel_local/v1",
        "n_slices": len(payloads),
        "n_metric_flips": sum(1 for p in payloads if p["metric_flip"]),
        "slices": payloads,
        "rows": summary_rows,
    }
    sj = args.out_dir / "expanded_panel_local_summary.json"
    sj.write_text(json.dumps(summary, indent=2, default=float))
    if summary_rows:
        sc = args.out_dir / "expanded_panel_local_summary.csv"
        with sc.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
            w.writeheader()
            for r in summary_rows:
                w.writerow(r)
    print(
        f"[panel-on-local] wrote {sj} ({summary['n_metric_flips']}/{summary['n_slices']} flips)"
    )


if __name__ == "__main__":
    main()
