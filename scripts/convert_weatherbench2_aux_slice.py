#!/usr/bin/env python3
"""Convert a small WeatherBench 2 global slice into repository-style HDF5.

This script is intentionally minimal and is designed for an auxiliary global-only
sanity check, not for reproducing the full OneForecast regional benchmark.

Design goals:
- consume a WeatherBench 2 zarr dataset at 240x121, 6-hour cadence
- select a tiny variable set aligned with the current paper (`u10`, `msl`)
- write a repository-compatible HDF5 file with key `fields` and shape [T, C, H, W]
- also write matching mean/std arrays so existing normalization code can be reused

Recommended usage:
  python scripts/convert_weatherbench2_aux_slice.py \
    --input-zarr /path/to/wb2_240x121.zarr \
    --output-h5 data/wb2_aux/test/wb2_aux_u10_msl.h5 \
    --output-mean data/wb2_aux/mean.npy \
    --output-std data/wb2_aux/std.npy \
    --start 2020-01-01 \
    --end 2020-01-15

Notes:
- The current repository global loader expects 69 channels and slices [:120, :240].
- To minimize downstream code changes, this script writes 69 channels, filling only
  the channel slots used by the auxiliary experiment and leaving all others zero.
- For the intended auxiliary experiment, we map:
    channel 65 -> u10
    channel 68 -> msl
- This keeps the existing `out_channels2 = [65, 68]` story conceptually aligned.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import xarray as xr


WB2_TO_REPO_CHANNEL = {
    "10m_u_component_of_wind": 65,
    "mean_sea_level_pressure": 68,
}

NUM_REPO_CHANNELS = 69
EXPECTED_LAT = 121
EXPECTED_LON = 240


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-zarr", required=True, type=str)
    parser.add_argument("--output-h5", required=True, type=Path)
    parser.add_argument("--output-mean", required=True, type=Path)
    parser.add_argument("--output-std", required=True, type=Path)
    parser.add_argument("--start", required=True, type=str, help="Inclusive start datetime, e.g. 2020-01-01")
    parser.add_argument("--end", required=True, type=str, help="Inclusive end datetime, e.g. 2020-01-15")
    parser.add_argument(
        "--variables",
        nargs="*",
        default=["10m_u_component_of_wind", "mean_sea_level_pressure"],
        help="WeatherBench 2 variable names to export.",
    )
    return parser.parse_args()


def validate_dataset(ds: xr.Dataset, variables: list[str]) -> None:
    for var in variables:
        if var not in ds:
            raise KeyError(f"Variable {var!r} not found in WeatherBench 2 dataset.")

    if "time" not in ds.dims or "latitude" not in ds.dims or "longitude" not in ds.dims:
        raise ValueError("Expected WeatherBench 2 dataset with dimensions time/latitude/longitude.")

    if ds.sizes["latitude"] != EXPECTED_LAT or ds.sizes["longitude"] != EXPECTED_LON:
        raise ValueError(
            f"Expected 240x121 WeatherBench 2 slice, got longitude={ds.sizes['longitude']} latitude={ds.sizes['latitude']}."
        )


def build_repo_tensor(ds: xr.Dataset, variables: list[str]) -> np.ndarray:
    time_len = ds.sizes["time"]
    fields = np.zeros((time_len, NUM_REPO_CHANNELS, EXPECTED_LAT, EXPECTED_LON), dtype=np.float32)

    for var in variables:
        repo_channel = WB2_TO_REPO_CHANNEL[var]
        values = ds[var].transpose("time", "latitude", "longitude").astype("float32").values
        fields[:, repo_channel, :, :] = values

    return fields


def build_stats(fields: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Match repository convention used by current inference code: [1, C]
    means = fields.mean(axis=(0, 2, 3), keepdims=False).astype(np.float32)[None, :]
    stds = fields.std(axis=(0, 2, 3), keepdims=False).astype(np.float32)[None, :]
    stds = np.where(stds < 1e-6, 1.0, stds)
    return means, stds


def main() -> None:
    args = parse_args()
    args.output_h5.parent.mkdir(parents=True, exist_ok=True)
    args.output_mean.parent.mkdir(parents=True, exist_ok=True)
    args.output_std.parent.mkdir(parents=True, exist_ok=True)

    open_kwargs = {}
    if args.input_zarr.startswith("gs://"):
        open_kwargs["storage_options"] = {"token": "anon"}

    try:
        ds = xr.open_zarr(args.input_zarr, consolidated=True, **open_kwargs)
    except Exception:
        ds = xr.open_zarr(args.input_zarr, consolidated=False, **open_kwargs)
    ds = ds.sel(time=slice(args.start, args.end))
    validate_dataset(ds, args.variables)

    fields = build_repo_tensor(ds, args.variables)
    means, stds = build_stats(fields)

    with h5py.File(args.output_h5, "w") as handle:
        handle.create_dataset("fields", data=fields, compression="gzip", compression_opts=4)
        handle.attrs["source"] = "weatherbench2_240x121_auxiliary_slice"
        handle.attrs["variables"] = ",".join(args.variables)
        handle.attrs["channel_mapping"] = ",".join(
            f"{var}->{WB2_TO_REPO_CHANNEL[var]}" for var in args.variables
        )
        handle.attrs["warning"] = (
            "Auxiliary global-only WeatherBench 2 slice for metric-sensitivity sanity checks; "
            "not a OneForecast regional benchmark reproduction."
        )

    np.save(args.output_mean, means)
    np.save(args.output_std, stds)

    print(f"Wrote HDF5 slice to: {args.output_h5}")
    print(f"Wrote mean stats to: {args.output_mean}")
    print(f"Wrote std stats to: {args.output_std}")
    print(f"Tensor shape: {fields.shape}")
    print("Populated channels:", {var: WB2_TO_REPO_CHANNEL[var] for var in args.variables})


if __name__ == "__main__":
    main()
