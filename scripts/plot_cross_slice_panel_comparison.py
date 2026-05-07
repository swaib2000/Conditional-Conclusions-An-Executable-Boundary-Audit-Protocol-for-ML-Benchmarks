#!/usr/bin/env python3
"""Render the weak-panel vs strong-panel comparison on the 7 real ERA5 slices.

Output: figs/cross_slice_panel_comparison.pdf

Inputs:
  runs/era5_real_slices/era5_real_slices_summary.json
      (weak panel: persistence vs blurred persistence)
  runs/expanded_model_panel_local/expanded_panel_local_summary.json
      (strong panel: persistence, blurred, climatology, graphcast, pangu, hres)

Visual punchline: the left panel has stars on Miami and Seattle (the two
flipping slices); the right panel has none.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WEAK = ROOT / "runs" / "era5_real_slices" / "era5_real_slices_summary.json"
STRONG = ROOT / "runs" / "expanded_model_panel_local" / "expanded_panel_local_summary.json"
OUT = ROOT / "figs" / "cross_slice_panel_comparison.pdf"

# Curated palette for the discrete model legend.
# Flip / no-flip indicators use the Okabe-Ito CVD-safe pair
# (vermillion #d55e00 / blue #0072b2) instead of the red/green default,
# so the "metric flip" star and summary text are readable for deuteranopia
# and protanopia.
MODEL_COLOR = {
    "persistence":         "#9e9e9e",  # grey
    "blurred_persistence": "#bcaaa4",  # warm tan
    "climatology":         "#ef9a9a",  # soft red
    "graphcast":           "#1f4ec3",  # blue
    "pangu":               "#7e57c2",  # purple
    "hres":                "#26a69a",  # teal
}
MODEL_PRETTY = {
    "persistence":         "persistence",
    "blurred_persistence": "blurred persistence",
    "climatology":         "climatology",
    "graphcast":           "GraphCast",
    "pangu":               "Pangu",
    "hres":                "HRES",
}


def load_data() -> tuple[list[dict], list[dict]]:
    weak_payload = json.loads(WEAK.read_text())
    strong_payload = json.loads(STRONG.read_text())
    weak_rows = []
    for r in weak_payload["rows"]:
        weak_rows.append(
            {
                "slice_id": r["slice_id"],
                "winner_aggregate": r["aggregate_winner"],
                "winner_tail": r["extreme_event_winner"],
                "metric_flip": bool(r["metric_sensitive_divergence"]),
            }
        )
    strong_rows = []
    by_id = {s["slice_id"]: s for s in strong_payload["slices"]}
    for r in weak_rows:
        s = by_id[r["slice_id"]]
        strong_rows.append(
            {
                "slice_id": s["slice_id"],
                "winner_aggregate": s["winner_aggregate"],
                "winner_tail": s["winner_tail"],
                "metric_flip": bool(s["metric_flip"]),
            }
        )
    return weak_rows, strong_rows


def draw_panel(ax, title: str, rows: list[dict]) -> None:
    n = len(rows)
    y_positions = np.arange(n)[::-1]  # top row is first

    cell_h = 0.78
    half_w = 0.5  # each half-cell width within the [0, 1] x range
    gap = 0.02   # tiny visual gap between halves

    for y, r in zip(y_positions, rows):
        agg_color = MODEL_COLOR.get(r["winner_aggregate"], "#cccccc")
        tail_color = MODEL_COLOR.get(r["winner_tail"], "#cccccc")
        # left half: aggregate winner
        ax.add_patch(
            mpatches.Rectangle(
                (0.0, y - cell_h / 2),
                half_w - gap / 2, cell_h,
                facecolor=agg_color, edgecolor="white", linewidth=0.6, zorder=2,
            )
        )
        # right half: tail winner
        ax.add_patch(
            mpatches.Rectangle(
                (half_w + gap / 2, y - cell_h / 2),
                half_w - gap / 2, cell_h,
                facecolor=tail_color, edgecolor="white", linewidth=0.6, zorder=2,
            )
        )

        # In-bar text labels: pretty model name
        ax.text(
            half_w / 2, y, MODEL_PRETTY.get(r["winner_aggregate"], r["winner_aggregate"]),
            ha="center", va="center", fontsize=7.0,
            color="white" if r["winner_aggregate"] in {"graphcast", "pangu", "hres"} else "#222",
            zorder=3,
        )
        ax.text(
            half_w + (half_w / 2), y,
            MODEL_PRETTY.get(r["winner_tail"], r["winner_tail"]),
            ha="center", va="center", fontsize=7.0,
            color="white" if r["winner_tail"] in {"graphcast", "pangu", "hres"} else "#222",
            zorder=3,
        )

        # Star marker if metric flip
        if r["metric_flip"]:
            ax.plot(
                1.07, y, marker="*", markersize=14,
                color="#d55e00", markeredgecolor="black", markeredgewidth=0.6,
                zorder=4,
            )

    ax.set_xlim(-0.02, 1.10)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([0.25, 0.75])
    ax.set_xticklabels(["aggregate winner", "tail winner"], fontsize=8.5)
    ax.tick_params(axis="x", which="both", length=0, pad=4)
    ax.set_yticks(y_positions)
    ax.set_yticklabels(
        [r["slice_id"][:-len("_real")] if r["slice_id"].endswith("_real") else r["slice_id"]
         for r in rows],
        fontsize=8.5, family="monospace",
    )
    ax.set_title(title, pad=8, fontsize=9.5)
    n_flips = sum(1 for r in rows if r["metric_flip"])
    flip_color = "#d55e00" if n_flips else "#0072b2"
    ax.text(
        0.5, -0.16, f"{n_flips}/{n} flips",
        transform=ax.transAxes, ha="center", va="top",
        fontsize=10, weight="bold", color=flip_color, style="italic",
    )

    for spine in ("top", "right", "left", "bottom"):
        ax.spines[spine].set_visible(False)
    ax.tick_params(axis="y", which="both", length=0, pad=2)


def render() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 9,
            "pdf.fonttype": 42,
        }
    )
    weak_rows, strong_rows = load_data()

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(8.0, 4.4), gridspec_kw={"wspace": 0.30}
    )
    draw_panel(ax_left, "Weak panel\n(persistence vs blurred)", weak_rows)
    draw_panel(
        ax_right,
        "Strong panel\n(adds GraphCast, Pangu, HRES, clim.)",
        strong_rows,
    )
    # Hide redundant y tick labels on the right panel to save space
    ax_right.set_yticklabels([])

    fig.suptitle(
        "Panel strength explains the local flips",
        fontsize=11.5, y=1.02,
    )

    # Discrete legend mapping model names to colors. Show only models that
    # appear as a winner in either panel, plus the star marker.
    appearing = set()
    for rows in (weak_rows, strong_rows):
        for r in rows:
            appearing.add(r["winner_aggregate"])
            appearing.add(r["winner_tail"])
    handles = []
    legend_order = ["graphcast", "blurred_persistence", "persistence", "climatology", "pangu", "hres"]
    for m in legend_order:
        if m in appearing:
            handles.append(
                mpatches.Patch(color=MODEL_COLOR[m], label=MODEL_PRETTY[m])
            )
    star_handle = plt.Line2D(
        [0], [0], marker="*", markersize=12,
        markerfacecolor="#d55e00", markeredgecolor="black", markeredgewidth=0.5,
        linestyle="", label="metric flip (aggregate $\\neq$ tail)",
    )
    handles.append(star_handle)
    fig.legend(
        handles=handles,
        loc="lower center", ncol=len(handles), frameon=False,
        bbox_to_anchor=(0.5, -0.01), fontsize=8.5,
    )

    fig.tight_layout(rect=(0, 0.10, 1, 0.94))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    render()
