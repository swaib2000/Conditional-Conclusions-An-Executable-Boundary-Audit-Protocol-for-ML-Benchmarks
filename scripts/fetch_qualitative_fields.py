#!/usr/bin/env python3
"""Fetch raw forecast / truth fields at a long lead for the qualitative
4-panel comparison figure (ERA5 truth vs persistence vs climatology vs
GraphCast).

We use the same WB2 2020-07 window the lead-time sweep is run on, and we
target lead = 10 days because that is exactly the lead at which the
metric-flip emerges in the body figures (Spearman drops from 1.0 at
<=5 d to 0.5 at 10 d). One target time within the window is selected so
the figure is interpretable; the choice of target is documented in the
output JSON.

Output: runs/qualitative_fields/qualitative_fields_2020_07_10d.npz with
arrays {truth, persistence, climatology, graphcast} of shape (H, W=121, 240)
on the WB2 conservative grid for the u10 channel, plus a small JSON
sidecar with init/target metadata.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "runs" / "qualitative_fields"

ERA5_240x121_ZARR = (
    "gs://weatherbench2/datasets/era5/"
    "1959-2022-6h-240x121_equiangular_with_poles_conservative.zarr"
)
GRAPHCAST_ZARR = (
    "gs://weatherbench2/datasets/graphcast/2020/"
    "date_range_2019-11-16_2021-02-01_12_hours-"
    "240x121_equiangular_with_poles_conservative.zarr"
)
LEAD_HOURS = 240  # 10 days
TARGET_TIME = "2020-07-15T00"  # mid-window, valid for both forecast windows
INIT_TIME_FOR_FORECAST = "2020-07-05T00"  # = TARGET_TIME - 240h
VAR = "10m_u_component_of_wind"


def open_zarr(url: str):
    import gcsfs
    import xarray as xr
    fs = gcsfs.GCSFileSystem(token="anon")
    return xr.open_zarr(
        fs.get_mapper(url.replace("gs://", "")),
        chunks=None, decode_timedelta=True,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    print(f"[qualitative] target time {TARGET_TIME}, lead {LEAD_HOURS}h")
    target_dt = pd.to_datetime(TARGET_TIME)
    init_dt = pd.to_datetime(INIT_TIME_FOR_FORECAST)
    lead = pd.to_timedelta(LEAD_HOURS, unit="h")

    print(f"[qualitative] opening ERA5 zarr")
    era5 = open_zarr(ERA5_240x121_ZARR)
    truth = era5[VAR].sel(time=TARGET_TIME).values.astype(np.float32)
    if truth.shape != (121, 240):
        truth = truth.T
    persistence = era5[VAR].sel(time=INIT_TIME_FOR_FORECAST).values.astype(np.float32)
    if persistence.shape != (121, 240):
        persistence = persistence.T

    print(f"[qualitative] computing climatology (2010..2018 mean)")
    clim = era5.sel(time=slice("2010-01-01", "2018-12-31"))[VAR].mean("time").values.astype(np.float32)
    if clim.shape != (121, 240):
        clim = clim.T

    print(f"[qualitative] opening GraphCast zarr")
    gc = open_zarr(GRAPHCAST_ZARR)
    graphcast = (
        gc[VAR]
        .sel(time=INIT_TIME_FOR_FORECAST, prediction_timedelta=lead)
        .values.astype(np.float32)
    )
    if graphcast.shape != (121, 240):
        graphcast = graphcast.T

    out_path = OUT_DIR / "qualitative_fields_2020_07_10d.npz"
    np.savez(
        out_path,
        truth=truth,
        persistence=persistence,
        climatology=clim,
        graphcast=graphcast,
    )
    meta = {
        "schema": "qualitative_fields/v1",
        "variable": VAR,
        "grid": "WB2 240x121 equiangular conservative",
        "target_time": str(target_dt),
        "init_time_for_forecast": str(init_dt),
        "lead_hours": LEAD_HOURS,
        "field_shapes": {k: list(v.shape) for k, v in dict(
            truth=truth, persistence=persistence,
            climatology=clim, graphcast=graphcast).items()},
        "rmse_vs_truth": {
            "persistence": float(np.sqrt(np.mean((persistence - truth) ** 2))),
            "climatology": float(np.sqrt(np.mean((clim - truth) ** 2))),
            "graphcast":   float(np.sqrt(np.mean((graphcast - truth) ** 2))),
        },
    }
    (OUT_DIR / "qualitative_fields_2020_07_10d.json").write_text(
        json.dumps(meta, indent=2)
    )
    print(f"[qualitative] wrote {out_path}")
    print(f"  RMSE vs truth: persistence={meta['rmse_vs_truth']['persistence']:.3f}  "
          f"clim={meta['rmse_vs_truth']['climatology']:.3f}  "
          f"graphcast={meta['rmse_vs_truth']['graphcast']:.3f}")


if __name__ == "__main__":
    main()
