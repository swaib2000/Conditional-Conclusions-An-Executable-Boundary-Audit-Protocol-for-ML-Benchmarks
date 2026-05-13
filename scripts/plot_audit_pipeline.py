#!/usr/bin/env python3
"""Audit-pipeline flowchart (engine view).

The audit driver is drawn as a large container box; the three downgrade
rules (missing file, hash mismatch, unparseable JSON) live INSIDE the
driver as sub-components. This makes explicit that the rules are part
of the driver's decision logic, not a separate stage. The diagram reads
as a clean left-to-right pipeline:

    Spec  ->  Audit driver (with internal rules)  ->  Claim-status JSON

Output: figs/audit_pipeline.{pdf,png}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figs" / "audit_pipeline.pdf"

# Okabe-Ito CVD-safe palette
C_BLUE       = "#0072b2"
C_BLUE_FILL  = "#dae9f4"
C_GREEN      = "#2e8b57"
C_GREEN_FILL = "#d6efe1"
C_AMBER      = "#e69f00"
C_AMBER_FILL = "#fdebcc"
C_RED        = "#d55e00"
C_RED_FILL   = "#fbe1d2"
C_DRV        = "#444444"
C_DRV_FILL   = "#f3f3f3"
C_INK        = "#1a1a1a"
C_GRAY       = "#666666"
C_ARROW      = "#222222"


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 10,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def rounded_box(ax, *, x, y, w, h, fill, edge,
                lw=1.4, radius=0.012, zorder=2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw, edgecolor=edge, facecolor=fill, zorder=zorder,
    )
    ax.add_patch(box)


def text_block(ax, *, cx, cy, lines, sizes, weights, colors,
               styles=None, families=None, line_gap=0.030, zorder=4):
    """Render a vertical stack of text lines centred at (cx, cy).

    `lines`/`sizes`/`weights`/`colors` are parallel lists. The total
    block is centred on cy.
    """
    n = len(lines)
    total_h = (n - 1) * line_gap if n > 1 else 0
    top = cy + total_h / 2
    styles = styles or [None] * n
    families = families or ["serif"] * n
    for i, (txt, sz, w, c) in enumerate(zip(lines, sizes, weights, colors)):
        ax.text(
            cx, top - i * line_gap, txt,
            ha="center", va="center",
            fontsize=sz, fontweight=w, color=c,
            style=styles[i] or "normal",
            family=families[i],
            zorder=zorder,
        )


def arrow(ax, x0, y0, x1, y1, *, color=C_ARROW, lw=2.6, ls="-",
          mutation_scale=24, zorder=3):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color, lw=lw, linestyle=ls,
            mutation_scale=mutation_scale,
            shrinkA=0, shrinkB=0,
        ),
        zorder=zorder,
    )


def render() -> None:
    configure_style()
    fig, ax = plt.subplots(figsize=(13.2, 5.6))
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.0)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    # Outer pipeline: Spec -- Driver (container) -- JSON
    spec_x, spec_w, spec_y, spec_h = 0.015, 0.175, 0.31, 0.32
    drv_x,  drv_w,  drv_y,  drv_h  = 0.215, 0.570, 0.08, 0.78
    out_x,  out_w,  out_y,  out_h  = 0.810, 0.180, 0.31, 0.32

    # ------------------------------------------------------------------
    # Spec box (left)
    # ------------------------------------------------------------------
    rounded_box(ax, x=spec_x, y=spec_y, w=spec_w, h=spec_h,
                fill=C_BLUE_FILL, edge=C_BLUE, lw=1.6)
    text_block(
        ax,
        cx=spec_x + spec_w / 2, cy=spec_y + spec_h / 2,
        lines=[
            "Spec  (YAML)",
            "declared",
            "assets, claims,",
            "required-evidence",
            "paths",
        ],
        sizes=[13.0, 9.2, 9.2, 9.2, 9.2],
        weights=["bold", "normal", "normal", "normal", "normal"],
        colors=[C_BLUE, C_INK, C_INK, C_INK, C_INK],
        styles=[None, "italic", "italic", "italic", "italic"],
        line_gap=0.032,
    )

    # ------------------------------------------------------------------
    # JSON box (right)
    # ------------------------------------------------------------------
    rounded_box(ax, x=out_x, y=out_y, w=out_w, h=out_h,
                fill=C_GREEN_FILL, edge=C_GREEN, lw=1.6)
    text_block(
        ax,
        cx=out_x + out_w / 2, cy=out_y + out_h / 2,
        lines=[
            "Claim-status",
            "JSON",
            "per-claim:",
            "supported / partial /",
            "unsupported,",
            "+ failure_reason",
        ],
        sizes=[13.0, 13.0, 9.2, 9.2, 9.2, 9.2],
        weights=["bold", "bold", "normal", "normal", "normal", "normal"],
        colors=[C_GREEN, C_GREEN, C_INK, C_INK, C_INK, C_INK],
        styles=[None, None, "italic", "italic", "italic", "italic"],
        line_gap=0.030,
    )

    # ------------------------------------------------------------------
    # Audit driver container (centre, large)
    # ------------------------------------------------------------------
    rounded_box(ax, x=drv_x, y=drv_y, w=drv_w, h=drv_h,
                fill=C_DRV_FILL, edge=C_DRV, lw=1.8, radius=0.022)

    # Driver title + subtitle stacked at the top of the container
    drv_title_cy = drv_y + drv_h - 0.075
    ax.text(
        drv_x + drv_w / 2, drv_title_cy,
        "Audit driver",
        ha="center", va="center",
        fontsize=14, fontweight="bold", color=C_DRV,
    )
    ax.text(
        drv_x + drv_w / 2, drv_title_cy - 0.045,
        "opens each required-evidence file at audit time and "
        "recomputes the verdict from on-disk evidence",
        ha="center", va="center",
        fontsize=9.6, color=C_GRAY, style="italic",
    )
    # Sub-section banner inside the driver
    ax.text(
        drv_x + drv_w / 2, drv_title_cy - 0.110,
        "Internal downgrade rules  ---  applied to every required-evidence path",
        ha="center", va="center",
        fontsize=9.8, fontweight="bold", color=C_INK,
    )

    # --- Three rule sub-boxes inside the driver, evenly spaced --------
    rule_y = drv_y + 0.040
    rule_h = 0.42
    inner_pad = 0.014
    inner_w = drv_w - 2 * inner_pad
    rule_w = (inner_w - 2 * 0.018) / 3   # 2 inter-rule gaps of 0.018
    rule_xs = [
        drv_x + inner_pad + i * (rule_w + 0.018)
        for i in range(3)
    ]

    rules = [
        {
            "title":    "Missing file",
            "subtitle": "required-evidence path\nnot found on disk",
            "action":   "status = unsupported\n(missing_evidence)",
            "edge": C_RED,   "fill": C_RED_FILL,
        },
        {
            "title":    "Hash mismatch",
            "subtitle": "asset declared sha256\ndoes not match\non-disk file",
            "action":   "row note +=\nINTEGRITY MISMATCH",
            "edge": C_AMBER, "fill": C_AMBER_FILL,
        },
        {
            "title":    "Unparseable JSON",
            "subtitle": "JSON fails to parse,\nor empty file,\nor CSV with only header",
            "action":   "status = unsupported\n(evidence_invalid)",
            "edge": C_RED,   "fill": C_RED_FILL,
        },
    ]
    for x, t in zip(rule_xs, rules):
        rounded_box(ax, x=x, y=rule_y, w=rule_w, h=rule_h,
                    fill=t["fill"], edge=t["edge"], lw=1.3, radius=0.014)
        # 3-row text stack inside each rule box
        cx_inside = x + rule_w / 2
        ax.text(
            cx_inside, rule_y + rule_h * 0.83, t["title"],
            ha="center", va="center",
            fontsize=11.5, fontweight="bold", color=t["edge"],
        )
        ax.text(
            cx_inside, rule_y + rule_h * 0.50, t["subtitle"],
            ha="center", va="center",
            fontsize=9.0, color=C_INK, style="italic",
        )
        ax.text(
            cx_inside, rule_y + rule_h * 0.18, t["action"],
            ha="center", va="center",
            fontsize=8.7, color=t["edge"], family="monospace",
        )

    # ------------------------------------------------------------------
    # Pipeline arrows: Spec -> Driver, Driver -> JSON
    # ------------------------------------------------------------------
    pipe_y = spec_y + spec_h / 2  # = out_y + out_h / 2 = 0.47
    arrow(ax,
          spec_x + spec_w + 0.005, pipe_y,
          drv_x - 0.005, pipe_y,
          lw=3.0, mutation_scale=26)
    arrow(ax,
          drv_x + drv_w + 0.005, pipe_y,
          out_x - 0.005, pipe_y,
          lw=3.0, mutation_scale=26)

    # ------------------------------------------------------------------
    # Top-of-figure section label
    # ------------------------------------------------------------------
    ax.text(
        0.5, 0.955, "Runtime contract",
        ha="center", va="center", fontsize=13, fontweight="bold", color=C_INK,
    )
    ax.text(
        0.5, 0.910,
        "each declared claim names its required evidence; if any rule "
        "fires, the driver downgrades the claim and records the reason",
        ha="center", va="center",
        fontsize=9.6, color=C_GRAY, style="italic",
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    render()
