#!/usr/bin/env python3
"""Build a local regional-test proxy from the official global 2020.h5 file.

This script does not claim to recreate the unpublished official regional HDF5.
Instead, it creates the smallest deterministic local artifact that matches the
published regional inference path:

- same timesteps as the official global test file used locally
- same logical HDF5 key: `fields`
- same logical shape expected by the loader: (T, 69, 336, 1416)
- only the required channels/crop are materialized on disk

The populated crop is a 6x bilinear upsample of the official global channels
65 and 68 from the window used by the coarse-upsample baseline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F


GLOBAL_CHANNELS = [65, 68]
GLOBAL_X = slice(36, 56)
GLOBAL_Y = slice(196, 236)
REGIONAL_X = slice(216, 336)
REGIONAL_Y = slice(1176, 1416)
REGIONAL_SHAPE = (69, 336, 1416)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--global-h5", required=True, type=Path)
    parser.add_argument("--output-h5", required=True, type=Path)
    parser.add_argument("--max-steps", type=int, default=1460)
    return parser.parse_args()


def upsample_window(global_window: np.ndarray) -> np.ndarray:
    """Upsample a [2, 20, 40] window to [2, 120, 240]."""
    tensor = torch.from_numpy(global_window).unsqueeze(0).to(dtype=torch.float32)
    up = F.interpolate(tensor, size=(120, 240), mode="bilinear", align_corners=False)
    return up.squeeze(0).cpu().numpy().astype(np.float32)


def main() -> None:
    args = parse_args()
    args.output_h5.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(args.global_h5, "r") as src:
        global_fields = src["fields"]
        num_steps = min(args.max_steps, global_fields.shape[0])

        with h5py.File(args.output_h5, "w") as dst:
            dset = dst.create_dataset(
                "fields",
                shape=(num_steps, *REGIONAL_SHAPE),
                maxshape=(num_steps, *REGIONAL_SHAPE),
                dtype="float32",
                chunks=(1, 1, REGIONAL_SHAPE[1], REGIONAL_SHAPE[2]),
                compression="gzip",
                compression_opts=4,
                fillvalue=0.0,
            )

            for t in range(num_steps):
                window = global_fields[t, GLOBAL_CHANNELS, GLOBAL_X, GLOBAL_Y]
                upsampled = upsample_window(np.asarray(window, dtype=np.float32))
                dset[t, GLOBAL_CHANNELS, REGIONAL_X, REGIONAL_Y] = upsampled

            dst.attrs["source"] = "official_global_2020_h5"
            dst.attrs["construction"] = (
                "local_proxy_bilinear_6x_from_global_channels_65_68_window_36_56_196_236"
            )
            dst.attrs["warning"] = (
                "This is a locally reconstructed regional proxy, not an upstream released official regional asset."
            )


if __name__ == "__main__":
    main()
