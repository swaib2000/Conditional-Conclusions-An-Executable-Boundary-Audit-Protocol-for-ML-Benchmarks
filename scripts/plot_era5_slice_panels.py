#!/usr/bin/env python3
"""Render a per-slice panel figure for the seven real ERA5 cross-slice windows.

Output: figs/era5_slice_panels.pdf (also .png)

Layout: 2 rows x 7 columns. Top row = time-mean mean sea level pressure (hPa,
viridis). Bottom row = time-mean 10m u-wind (m/s, RdBu_r diverging at 0). Each
slice file is centered (in longitude) on its city by the fetch pipeline, so the
city marker sits near the panel center. Slice IDs are shown without the
"_real" suffix.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "era5_real_slices"
OUT_PDF = ROOT / "figs" / "era5_slice_panels.pdf"
OUT_PNG = ROOT / "figs" / "era5_slice_panels.png"

SLICES = [
    "nyc_winter_real",
    "nyc_spring_real",
    "nyc_summer_real",
    "nyc_autumn_real",
    "miami_summer_real",
    "denver_winter_real",
    "seattle_autumn_real",
]
U10_CH = 65
MSL_CH = 68


def pretty(slice_id: str) -> str:
    return slice_id[: -len("_real")] if slice_id.endswith("_real") else slice_id


def load_means(slice_id: str) -> tuple[np.ndarray, np.ndarray]:
    h5_path = DATA_DIR / f"{slice_id}.h5"
    with h5py.File(h5_path, "r") as fh:
        fields = fh["fields"][:]
    u10_mean = fields[:, U10_CH, :, :].mean(axis=0)
    msl_mean = fields[:, MSL_CH, :, :].mean(axis=0) / 100.0  # Pa -> hPa
    return msl_mean, u10_mean


def render() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "pdf.fonttype": 42,
        }
    )

    msl_panels: list[np.ndarray] = []
    u10_panels: list[np.ndarray] = []
    for sid in SLICES:
        msl, u10 = load_means(sid)
        msl_panels.append(msl)
        u10_panels.append(u10)

    msl_min = min(p.min() for p in msl_panels)
    msl_max = max(p.max() for p in msl_panels)
    u10_abs = max(max(abs(p.min()), abs(p.max())) for p in u10_panels)

    n = len(SLICES)
    fig, axes = plt.subplots(
        2, n,
        figsize=(1.7 * n + 0.7, 4.0),
        gridspec_kw={"wspace": 0.08, "hspace": 0.18, "right": 0.92},
    )

    msl_im = None
    u10_im = None
    n_lat = msl_panels[0].shape[0]
    n_lon = msl_panels[0].shape[1]
    cy, cx = n_lat // 2, n_lon // 2  # city is centered in the rolled grid

    for col, sid in enumerate(SLICES):
        ax_top = axes[0, col]
        msl_im = ax_top.imshow(
            msl_panels[col], cmap="viridis",
            vmin=msl_min, vmax=msl_max,
            origin="upper", aspect="auto",
        )
        ax_top.plot(cx, cy, marker="o", markersize=3.0,
                    markerfacecolor="white", markeredgecolor="black",
                    markeredgewidth=0.6)
        ax_top.set_xticks([]); ax_top.set_yticks([])
        ax_top.set_title(pretty(sid), fontsize=8.5, family="monospace", pad=3)

        ax_bot = axes[1, col]
        u10_im = ax_bot.imshow(
            u10_panels[col], cmap="RdBu_r",
            vmin=-u10_abs, vmax=u10_abs,
            origin="upper", aspect="auto",
        )
        ax_bot.plot(cx, cy, marker="o", markersize=3.0,
                    markerfacecolor="white", markeredgecolor="black",
                    markeredgewidth=0.6)
        ax_bot.set_xticks([]); ax_bot.set_yticks([])

    axes[0, 0].set_ylabel("MSL (hPa)\nmean over 15 d", fontsize=8.5)
    axes[1, 0].set_ylabel("U10 (m/s)\nmean over 15 d", fontsize=8.5)

    # Shared colorbars on the right of each row.
    cbar_top_ax = fig.add_axes([0.935, 0.555, 0.012, 0.32])
    cbar_bot_ax = fig.add_axes([0.935, 0.13, 0.012, 0.32])
    fig.colorbar(msl_im, cax=cbar_top_ax)
    fig.colorbar(u10_im, cax=cbar_bot_ax)
    cbar_top_ax.tick_params(labelsize=7.5)
    cbar_bot_ax.tick_params(labelsize=7.5)

    fig.suptitle(
        "Time-mean MSL (top) and U10 (bottom) for the seven real ERA5 cross-slice windows. "
        "Each panel is centered (in longitude) on the slice city; the white dot marks the city.",
        fontsize=8.5, y=0.995,
    )

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT_PDF}")


if __name__ == "__main__":
    render()
