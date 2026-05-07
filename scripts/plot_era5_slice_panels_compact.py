#!/usr/bin/env python3
"""Compact 4-col x 2-row figure for the seven real ERA5 cross-slice windows.

Each panel shows the time-mean MSL field (filled, viridis, hPa) with
time-mean U10 isolines overlaid (m/s). The 8th cell holds the U10
colour-key as a small reference.

Output: figs/era5_slice_panels_compact.pdf (also .png)
"""

from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "era5_real_slices"
OUT_PDF = ROOT / "figs" / "era5_slice_panels_compact.pdf"
OUT_PNG = ROOT / "figs" / "era5_slice_panels_compact.png"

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


def load_means(slice_id: str):
    h5_path = DATA_DIR / f"{slice_id}.h5"
    with h5py.File(h5_path, "r") as fh:
        fields = fh["fields"][:]
    u10_mean = fields[:, U10_CH, :, :].mean(axis=0)
    msl_mean = fields[:, MSL_CH, :, :].mean(axis=0) / 100.0
    return msl_mean, u10_mean


def render() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 8.5,
            "pdf.fonttype": 42,
        }
    )

    panels = [load_means(sid) for sid in SLICES]
    msl_min = min(p[0].min() for p in panels)
    msl_max = max(p[0].max() for p in panels)

    fig = plt.figure(figsize=(7.0, 3.6))
    gs = fig.add_gridspec(
        2, 4, wspace=0.08, hspace=0.30, left=0.04, right=0.93,
        top=0.92, bottom=0.06,
    )

    n_lat, n_lon = panels[0][0].shape
    cy, cx = n_lat // 2, n_lon // 2

    msl_im = None
    for idx, sid in enumerate(SLICES):
        row, col = divmod(idx, 4)
        ax = fig.add_subplot(gs[row, col])
        msl, u10 = panels[idx]
        msl_im = ax.imshow(
            msl, cmap="viridis", vmin=msl_min, vmax=msl_max,
            origin="upper", aspect="auto",
        )
        levels = np.linspace(-15, 15, 7)
        cs = ax.contour(
            u10, levels=levels, colors="white",
            linewidths=0.45, alpha=0.85,
        )
        ax.clabel(cs, inline=True, fontsize=5.5, fmt="%d")
        ax.plot(cx, cy, marker="o", markersize=3.5,
                markerfacecolor="#d55e00", markeredgecolor="black",
                markeredgewidth=0.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(pretty(sid), fontsize=8.5, family="monospace", pad=2)

    # Hide the unused 8th cell and place a small textual legend there.
    ax_blank = fig.add_subplot(gs[1, 3])
    ax_blank.set_axis_off()
    ax_blank.text(
        0.05, 0.85,
        "Filled colour: MSL (hPa)\nWhite contours: U10 (m/s)\nat -15, -10, -5, 0, 5, 10, 15\nOrange dot: city centre",
        transform=ax_blank.transAxes,
        fontsize=7.5, va="top", family="serif",
    )

    cbar_ax = fig.add_axes([0.94, 0.10, 0.012, 0.80])
    cb = fig.colorbar(msl_im, cax=cbar_ax)
    cb.set_label("MSL (hPa)", fontsize=8)
    cbar_ax.tick_params(labelsize=7.5)

    OUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PDF, dpi=300, bbox_inches="tight")
    fig.savefig(OUT_PNG, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT_PDF}")


if __name__ == "__main__":
    render()
