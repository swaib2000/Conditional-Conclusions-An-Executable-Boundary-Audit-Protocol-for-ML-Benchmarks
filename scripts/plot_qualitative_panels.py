#!/usr/bin/env python3
"""Qualitative four-panel comparison of forecast fields at a long lead.

Plots ERA5 truth vs persistence vs climatology vs GraphCast on the
WB2 240x121 conservative grid for a single (target_time, lead) pair
where the metric flip emerges in the body figures (target=2020-07-15
00:00 UTC, lead = 10 days, u10 channel).

The four panels share a common colour scale and mark the per-panel
RMSE-vs-truth in the title so the visual comparison maps onto the
quantitative finding directly.

Output: figs/qualitative_panels.{pdf,png}
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_NPZ = ROOT / "runs" / "qualitative_fields" / "qualitative_fields_2020_07_10d.npz"
SRC_META = ROOT / "runs" / "qualitative_fields" / "qualitative_fields_2020_07_10d.json"
OUT = ROOT / "figs" / "qualitative_panels.pdf"


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9.5,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def render() -> None:
    configure_style()
    if not SRC_NPZ.exists():
        raise RuntimeError(
            f"Qualitative fields not yet on disk: {SRC_NPZ}. "
            "Run scripts/fetch_qualitative_fields.py first."
        )
    data = np.load(SRC_NPZ)
    meta = json.loads(SRC_META.read_text())
    truth = data["truth"]
    fields = {
        "ERA5 truth":       truth,
        "Persistence":      data["persistence"],
        "Climatology":      data["climatology"],
        "GraphCast":        data["graphcast"],
    }
    rmse = meta["rmse_vs_truth"]
    rmse_label = {
        "ERA5 truth": None,
        "Persistence": rmse["persistence"],
        "Climatology": rmse["climatology"],
        "GraphCast":   rmse["graphcast"],
    }

    # Shared colour scale across panels
    abs_max = float(max(abs(truth).max(), max(abs(v).max() for v in fields.values())))
    vmin, vmax = -abs_max, abs_max

    fig, axes = plt.subplots(
        1, 4, figsize=(13.8, 3.4),
        gridspec_kw={"wspace": 0.08, "right": 0.93, "top": 0.84, "bottom": 0.10},
    )
    n_lat, n_lon = truth.shape  # 121 x 240
    cy, cx = n_lat // 2, n_lon // 2

    im = None
    for ax, (name, field) in zip(axes, fields.items()):
        im = ax.imshow(
            field, cmap="RdBu_r", vmin=vmin, vmax=vmax,
            origin="upper", aspect="auto",
        )
        ax.set_xticks([]); ax.set_yticks([])
        title = name
        if rmse_label[name] is not None:
            title = f"{name}\nRMSE vs.\\ truth: {rmse_label[name]:.2f}\\,m/s"
        ax.set_title(title, fontsize=10.5, pad=4)

    # Shared colorbar on the right
    cbar_ax = fig.add_axes([0.94, 0.18, 0.012, 0.62])
    cb = fig.colorbar(im, cax=cbar_ax)
    cb.set_label("u10  (m/s)", fontsize=9)
    cbar_ax.tick_params(labelsize=8)

    fig.suptitle(
        f"10-day forecast at {meta['target_time']} (init {meta['init_time_for_forecast']}, "
        f"WB2 240$\\times$121 grid) -- u10 wind component. "
        f"Persistence and climatology saturate; GraphCast preserves synoptic structure but smooths extremes.",
        fontsize=10, y=0.99,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    render()
