#!/usr/bin/env python3
"""Render the benchmark provenance and evidence map.

Output: figs/benchmark_provenance_evidence_map.pdf

Boxes:  Public assets (top row, blue/orange/purple)
        Local artifacts (middle row, green/yellow/teal)
        Final claim boundary (bottom row, slate)
Arrows: each top-row box flows down into the corresponding middle-row box,
        and all three middle-row boxes converge into the final claim boundary.

The figure is intentionally hand-laid-out (no graphviz dependency) so it
re-renders deterministically and the text always fits inside its box.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figs" / "benchmark_provenance_evidence_map.pdf"


# Palette: muted, NeurIPS-friendly.
COLORS = {
    "public_global":  "#cfe3ff",  # blue
    "public_gap":     "#ffe4c0",  # warm orange
    "proxy":          "#e6dcff",  # purple
    "subset":         "#d6efd9",  # green
    "shift":          "#fff5b8",  # yellow
    "validation":     "#cdeae4",  # teal
    "claim":          "#dfe5ec",  # slate
}
EDGE = "#5c6470"
TITLE_COLOR = "#1a1a1a"
BODY_COLOR = "#2d2d2d"


def add_box(ax, x, y, w, h, color, title, body):
    """Draw one rounded box with a bold title and a soft body block.

    All coordinates are in axes data units. Body text is rendered as a
    multi-line string; we keep it short enough that it fits inside (w, h)
    at the chosen font sizes.
    """
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.05",
        linewidth=0.9, edgecolor=EDGE, facecolor=color, zorder=2,
    )
    ax.add_patch(box)
    # Title centered horizontally, anchored near the top.
    ax.text(
        x + w / 2, y + h - 0.08, title,
        ha="center", va="top",
        fontsize=9.5, weight="bold", color=TITLE_COLOR, zorder=3,
    )
    # Body left-aligned beneath the title.
    ax.text(
        x + 0.10, y + h - 0.32, body,
        ha="left", va="top",
        fontsize=7.6, color=BODY_COLOR, family="serif", zorder=3,
        linespacing=1.25,
    )


def draw_arrow(ax, x0, y0, x1, y1, color="#666"):
    arrow = mpatches.FancyArrowPatch(
        (x0, y0), (x1, y1),
        arrowstyle="-|>", mutation_scale=10,
        linewidth=0.9, color=color, zorder=1,
    )
    ax.add_patch(arrow)


def render() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "pdf.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(11.0, 6.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.set_aspect("equal")
    ax.axis("off")

    # Top header
    ax.text(
        6.0, 6.85, "Benchmark Provenance and Evidence Map",
        ha="center", va="top", fontsize=12.5, weight="bold",
        color=TITLE_COLOR,
    )
    ax.text(
        6.0, 6.45,
        "Public official assets, local derived artifacts, and the final "
        "reviewer-safe claim.",
        ha="center", va="top", fontsize=8.8, color="#444",
    )

    # ------------- Top row: public asset boundary --------------------------- #
    box_w, box_h = 3.5, 1.95
    y_top = 3.95
    gap = 0.40
    x_left = 0.4
    x_mid = x_left + box_w + gap
    x_right = x_mid + box_w + gap

    add_box(
        ax, x_left, y_top, box_w, box_h, COLORS["public_global"],
        "Official Public Global Assets",
        "Source: HuggingFace OneForecast release\n"
        "Assets:\n"
        "  - global test 2020.h5\n"
        "  - global checkpoint\n"
        "  - mean / std normalization\n"
        "Supports: official global reproduction",
    )
    add_box(
        ax, x_mid, y_top, box_w, box_h, COLORS["public_gap"],
        "Public Regional Asset Gap",
        "Documented but not publicly exposed:\n"
        "  - regional test 2020.h5\n"
        "  - regional train / valid HDF5 files\n"
        "Implication: no asset-complete\n"
        "public regional benchmark.",
    )
    add_box(
        ax, x_right, y_top, box_w, box_h, COLORS["proxy"],
        "Local Regional Proxy",
        "Built from the official global 2020.h5\n"
        "via a deterministic crop / upsample.\n"
        "Supports: pipeline feasibility only.\n"
        "Not official benchmark evidence.",
    )

    # ------------- Middle row: local evidence ------------------------------- #
    y_mid = 1.45
    add_box(
        ax, x_left, y_mid, box_w, box_h, COLORS["subset"],
        "Local Structured Real Subset",
        "Files: global, regional real_subset.h5\n"
        "Supports: full-vs-coarse scaling\n"
        "(10 / 25 / 50 / 75 / 100%, 3 seeds)\n"
        "+ paired bootstrap CIs.",
    )
    add_box(
        ax, x_mid, y_mid, box_w, box_h, COLORS["shift"],
        "Cross-Slice Shift Set",
        "Constructed seasonal slices and 7\n"
        "real ERA5 windows pulled from\n"
        "WB2 ARCO at the same locations.\n"
        "Supports: metric-sensitive shift\n"
        "analysis (primary vs cross-slice).",
    )
    add_box(
        ax, x_right, y_mid, box_w, box_h, COLORS["validation"],
        "Official-Stack Validation",
        "DGL ordering-preservation check\n"
        "+ official global GPU execution.\n"
        "Supports: implementation\n"
        "robustness and public-path realism.",
    )

    # ------------- Bottom: claim boundary ----------------------------------- #
    claim_w = 7.0
    claim_x = (12 - claim_w) / 2
    claim_y = 0.05
    add_box(
        ax, claim_x, claim_y, claim_w, 1.05, COLORS["claim"],
        "Final Claim Boundary",
        "Regional-vs-coarse conclusions are metric-sensitive in the publicly\n"
        "reproducible OneForecast setting; exact public regional reproduction\n"
        "is blocked by missing regional benchmark assets.",
    )

    # ------------- Arrows --------------------------------------------------- #
    # Top -> Middle (each column flows down)
    for x in (x_left, x_mid, x_right):
        draw_arrow(ax, x + box_w / 2, y_top, x + box_w / 2, y_mid + box_h)

    # Middle -> Final (three converging arrows)
    final_top_y = claim_y + 1.05
    final_top_x = claim_x + claim_w / 2
    for x in (x_left, x_mid, x_right):
        draw_arrow(ax, x + box_w / 2, y_mid, final_top_x, final_top_y)

    fig.tight_layout(pad=0.4)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    render()
