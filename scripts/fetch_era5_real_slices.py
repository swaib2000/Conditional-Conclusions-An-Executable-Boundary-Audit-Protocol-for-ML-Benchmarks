#!/usr/bin/env python3
"""Pull real ERA5 windows from WeatherBench-2 ARCO and run the metric-sensitivity check.

For each of the seven slice specs already used by ``run_multi_cross_slice_validation.py``
(NYC winter/spring/summer/autumn, Miami summer, Denver winter, Seattle autumn) we
extract a 240x121 lat/lon window from the WB2 ARCO ERA5 zarr at u10 / msl, write
a per-slice HDF5 file in the same shape that
``scripts/evaluate_weatherbench2_aux.py`` already consumes, and then run the
existing persistence vs blurred-persistence metric-sensitivity check against
each slice.

Outputs:
- ``data/era5_real_slices/<slice_id>.h5``
- ``runs/era5_real_slices/<slice_id>.json``
- ``runs/era5_real_slices/era5_real_slices_summary.json`` (aggregate)
- ``runs/era5_real_slices/era5_real_slices_summary.csv``

This is the artifact that backs the L3 real-ERA5 claim in the boundary audit
spec for OneForecast.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_SCRIPT = ROOT / "scripts" / "evaluate_weatherbench2_aux.py"
DEFAULT_ZARR = "gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721.zarr"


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


# Channel slot mapping in the existing repo HDF5 schema.
WB2_CHANNEL = {"10m_u_component_of_wind": 65, "mean_sea_level_pressure": 68}
N_REPO_CHANNELS = 69
WINDOW_LAT = 121
WINDOW_LON = 240


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--zarr", default=DEFAULT_ZARR)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data" / "era5_real_slices")
    p.add_argument("--runs-dir", type=Path, default=ROOT / "runs" / "era5_real_slices")
    p.add_argument("--max-slices", type=int, default=None)
    p.add_argument("--reuse-existing", action="store_true",
                   help="Reuse already-downloaded HDF5 slices.")
    p.add_argument(
        "--python",
        type=Path,
        default=Path(os.environ.get("PYTHON", "python3")),
        help="Python interpreter used to run the WB2 evaluator subprocess.",
    )
    return p.parse_args()


def open_dataset(zarr_url: str):
    import gcsfs
    import xarray as xr
    if zarr_url.startswith("gs://"):
        fs = gcsfs.GCSFileSystem(token="anon")
        return xr.open_zarr(fs.get_mapper(zarr_url), chunks=None)
    return xr.open_zarr(zarr_url, chunks=None)


def local_window(ds, lat_center: float, lon_center: float):
    """Pick a contiguous 121x240 (lat, lon) window centered on the requested point.

    The native grid is 721x1440 at 0.25 deg, latitude descending from +90 to -90
    and longitude ascending from 0 to 360. We center the window so the slice is
    a true *local* extract, which lets each location produce different per-pixel
    statistics (otherwise a global stride would yield identical fields across
    locations and the metric-sensitivity check would be meaningless).
    """
    lats = ds.latitude.values
    lons = ds.longitude.values
    lon_center_360 = lon_center % 360.0
    lat_idx = int(np.argmin(np.abs(lats - lat_center)))
    lon_idx = int(np.argmin(np.abs(lons - lon_center_360)))
    half_lat = WINDOW_LAT // 2
    half_lon = WINDOW_LON // 2
    lat_start = max(0, min(len(lats) - WINDOW_LAT, lat_idx - half_lat))
    lon_start_raw = lon_idx - half_lon
    lon_indices = (np.arange(WINDOW_LON) + lon_start_raw) % len(lons)
    lat_slice = slice(lat_start, lat_start + WINDOW_LAT)
    return {
        "lat_idx": lat_idx,
        "lon_idx": lon_idx,
        "lat_value": float(lats[lat_idx]),
        "lon_value": float(lons[lon_idx]),
        "lat_slice": lat_slice,
        "lon_indices": lon_indices,
    }


def materialize_slice(ds, spec: SliceSpec):
    win = local_window(ds, spec.latitude, spec.longitude)
    sub = ds.sel(time=slice(spec.start, spec.end))
    sub = sub.isel(latitude=win["lat_slice"])
    sub = sub.isel(longitude=xr_indexer(win["lon_indices"]))
    u10 = sub["10m_u_component_of_wind"].values.astype(np.float32)
    msl = sub["mean_sea_level_pressure"].values.astype(np.float32)
    if u10.shape[1:] != (WINDOW_LAT, WINDOW_LON):
        raise RuntimeError(f"unexpected u10 shape {u10.shape}")
    times = sub.time.values
    win_meta = {
        "lat_value": win["lat_value"],
        "lon_value": win["lon_value"],
        "lat_idx": int(win["lat_idx"]),
        "lon_idx": int(win["lon_idx"]),
    }
    return u10, msl, times, win_meta


def xr_indexer(indices):
    """Wrap an integer index array for xarray's positional .isel selection."""
    import xarray as xr
    return xr.DataArray(indices, dims=["longitude"])


def write_slice_h5(out_path: Path, u10: np.ndarray, msl: np.ndarray) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = np.zeros((u10.shape[0], N_REPO_CHANNELS, WINDOW_LAT, WINDOW_LON), dtype=np.float32)
    fields[:, WB2_CHANNEL["10m_u_component_of_wind"], :, :] = u10
    fields[:, WB2_CHANNEL["mean_sea_level_pressure"], :, :] = msl
    with h5py.File(out_path, "w") as fh:
        fh.create_dataset("fields", data=fields, compression="gzip")


def run_eval_subprocess(python: Path, h5_path: Path, json_out: Path, csv_out: Path) -> None:
    json_out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(python),
        str(EVAL_SCRIPT),
        "--input-h5", str(h5_path),
        "--output-json", str(json_out),
        "--output-csv", str(csv_out),
    ]
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        sys.stderr.write(proc.stdout + "\n" + proc.stderr + "\n")
        raise RuntimeError(f"evaluate failed for {h5_path}")


def main() -> None:
    args = parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    args.runs_dir.mkdir(parents=True, exist_ok=True)

    print(f"[era5-real-slices] opening {args.zarr}")
    ds = open_dataset(args.zarr)

    rows = []
    for spec in SLICES[: args.max_slices] if args.max_slices else SLICES:
        h5_path = args.data_dir / f"{spec.slice_id}.h5"
        if args.reuse_existing and h5_path.exists():
            print(f"  reuse {h5_path}")
            with h5py.File(h5_path, "r") as fh:
                fields = fh["fields"][:]
            n_time = fields.shape[0]
            window_meta = None
        else:
            print(f"  fetch {spec.slice_id} {spec.start}..{spec.end} @ ({spec.latitude}, {spec.longitude})")
            u10, msl, times, window_meta = materialize_slice(ds, spec)
            write_slice_h5(h5_path, u10, msl)
            n_time = u10.shape[0]

        json_out = args.runs_dir / f"{spec.slice_id}.json"
        csv_out = args.runs_dir / f"{spec.slice_id}.csv"
        run_eval_subprocess(args.python, h5_path, json_out, csv_out)

        with json_out.open() as fh:
            payload = json.load(fh)
        models = {m["name"]: m for m in payload["models"]}
        comparison = payload["comparison"]
        rows.append(
            {
                "slice_id": spec.slice_id,
                "location": spec.location,
                "season": spec.season,
                "start": spec.start,
                "end": spec.end,
                "latitude": spec.latitude,
                "longitude": spec.longitude,
                "n_time": int(n_time),
                "persistence_aggregate_rmse": models["persistence"]["aggregate_rmse"],
                "persistence_extreme_event_rmse": models["persistence"]["extreme_event_rmse"],
                "blurred_aggregate_rmse": models["blurred_persistence"]["aggregate_rmse"],
                "blurred_extreme_event_rmse": models["blurred_persistence"]["extreme_event_rmse"],
                "delta_aggregate_persistence_minus_blurred": comparison[
                    "aggregate_rmse_delta_persistence_minus_blurred"
                ],
                "delta_extreme_persistence_minus_blurred": comparison[
                    "extreme_event_rmse_delta_persistence_minus_blurred"
                ],
                "aggregate_winner": comparison["aggregate_winner"],
                "extreme_event_winner": comparison["extreme_event_winner"],
                "metric_sensitive_divergence": bool(comparison["metric_sensitive_divergence"]),
                "json_path": str(json_out.relative_to(ROOT)),
            }
        )

    summary = {
        "schema": "era5_real_slices/v1",
        "zarr": args.zarr,
        "n_slices": len(rows),
        "rows": rows,
        "n_metric_divergent": sum(1 for r in rows if r["metric_sensitive_divergence"]),
        "n_aggregate_blurred_wins": sum(1 for r in rows if r["aggregate_winner"] == "blurred_persistence"),
        "n_extreme_blurred_wins": sum(1 for r in rows if r["extreme_event_winner"] == "blurred_persistence"),
    }
    out_json = args.runs_dir / "era5_real_slices_summary.json"
    out_csv = args.runs_dir / "era5_real_slices_summary.csv"
    out_json.write_text(json.dumps(summary, indent=2, default=float))

    if rows:
        with out_csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow(r)

    print(f"[era5-real-slices] wrote {out_json}")
    print(f"  metric divergent slices: {summary['n_metric_divergent']}/{summary['n_slices']}")


if __name__ == "__main__":
    main()
