#!/usr/bin/env python3
"""Audit-pipeline flowchart.

A single box-and-arrow diagram showing the runtime contract of the
boundary audit driver: a YAML spec is consumed, on-disk evidence is
checked at audit time, and a machine-readable claim-status JSON is
emitted. The three downgrade triggers (missing file, hash mismatch,
unparseable JSON) are drawn as labelled feedback edges from the
"required evidence" check back into the claim-status output.

This figure exists to make the conceptual delta over static documentation
artifacts (datasheets, model cards, REFORMS, Croissant) visible at a
glance, in answer to R1's "what does this catch that a datasheet
doesn't" question.

Output: figs/audit_pipeline.{pdf,png}
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figs" / "audit_pipeline.pdf"

# Okabe-Ito CVD-safe palette
C_BLUE = "#0072b2"
C_GREEN = "#2e8b57"
C_GREEN_FILL = "#d6efe1"
C_AMBER = "#e69f00"
C_AMBER_FILL = "#fdebcc"
C_RED = "#d55e00"
C_RED_FILL = "#fbe1d2"
C_GRAY = "#444444"
C_GRAY_FILL = "#eeeeee"
C_INK = "#1a1a1a"
C_BLUE_FILL = "#dae9f4"


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9.5,
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def rounded_box(ax, *, x, y, w, h, fill, edge, text=None, subtext=None,
                lw=1.2, radius=0.04, text_size=10, text_weight="bold",
                subtext_size=8.5, text_color=None, mono=False, zorder=2):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw, edgecolor=edge, facecolor=fill, zorder=zorder,
    )
    ax.add_patch(box)
    if text is not None:
        ax.text(
            x + w / 2, y + h * (0.66 if subtext else 0.5), text,
            ha="center", va="center", fontsize=text_size,
            fontweight=text_weight, color=text_color or C_INK,
            family=("monospace" if mono else "serif"), zorder=zorder + 1,
        )
    if subtext is not None:
        ax.text(
            x + w / 2, y + h * 0.30, subtext,
            ha="center", va="center", fontsize=subtext_size,
            color=text_color or C_INK, style="italic",
            family=("monospace" if mono else "serif"), zorder=zorder + 1,
        )


def render() -> None:
    configure_style()
    fig, ax = plt.subplots(figsize=(11.0, 4.8))
    ax.set_xlim(0, 1.0); ax.set_ylim(0, 1.0)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)

    # Layout coordinates ----------------------------------------------------
    # 3 main stages along the x-axis. Vertical strip with the 3 downgrade
    # triggers is rendered between stage 2 (driver) and stage 3 (output).
    spec_x, spec_y, spec_w, spec_h = 0.02, 0.48, 0.20, 0.30
    drv_x,  drv_y,  drv_w,  drv_h  = 0.30, 0.48, 0.22, 0.30
    out_x,  out_y,  out_w,  out_h  = 0.78, 0.48, 0.20, 0.30

    # Spec
    rounded_box(
        ax, x=spec_x, y=spec_y, w=spec_w, h=spec_h,
        fill=C_BLUE_FILL, edge=C_BLUE,
        text="Spec (YAML)",
        subtext="declared assets, claims,\nrequired-evidence paths",
        text_size=11.5,
    )

    # Audit driver
    rounded_box(
        ax, x=drv_x, y=drv_y, w=drv_w, h=drv_h,
        fill=C_GRAY_FILL, edge=C_GRAY,
        text="Audit driver",
        subtext="recomputes verdict\nfrom on-disk evidence\nat audit time",
        text_size=11.5,
    )

    # Claim-status JSON
    rounded_box(
        ax, x=out_x, y=out_y, w=out_w, h=out_h,
        fill=C_GREEN_FILL, edge=C_GREEN,
        text="Claim-status JSON",
        subtext="per-claim: supported /\npartial / unsupported\n+ failure_reason",
        text_size=11.5,
    )

    # Forward arrows: spec -> driver -> output
    for (x0, x1, y) in [
        (spec_x + spec_w, drv_x, spec_y + spec_h / 2),
        (drv_x + drv_w, out_x, drv_y + drv_h / 2),
    ]:
        ax.annotate(
            "", xy=(x1, y), xytext=(x0, y),
            arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.35",
                            color="#555555", lw=2.0, mutation_scale=10,
                            shrinkA=2, shrinkB=2),
            zorder=1,
        )

    # ---- Three downgrade triggers (below the main flow) -----------------
    trig_y = 0.10
    trig_h = 0.22
    trig_w = 0.20
    trig_xs = [0.05, 0.40, 0.74]
    triggers = [
        ("Missing file",
         "required-evidence path\nnot found on disk",
         "status = unsupported\n(missing_evidence)",
         C_RED, C_RED_FILL),
        ("Hash mismatch",
         "asset declared sha256\ndoes not match on-disk file",
         "row note +=\nINTEGRITY MISMATCH",
         C_AMBER, C_AMBER_FILL),
        ("Unparseable JSON",
         "JSON fails to parse,\nor empty file, or\nCSV with only a header",
         "status = unsupported\n(evidence_invalid)",
         C_RED, C_RED_FILL),
    ]
    for (tx, (title, cond, action, edge, fill)) in zip(trig_xs, triggers):
        # Box only (no built-in text)
        rounded_box(
            ax, x=tx, y=trig_y, w=trig_w, h=trig_h,
            fill=fill, edge=edge, lw=1.2,
        )
        # Three stacked rows: title (top), condition (middle), action (bottom)
        ax.text(
            tx + trig_w / 2, trig_y + trig_h * 0.83, title,
            ha="center", va="center", fontsize=10.5, fontweight="bold",
            color=edge,
        )
        ax.text(
            tx + trig_w / 2, trig_y + trig_h * 0.50, cond,
            ha="center", va="center", fontsize=8.5, color=C_INK,
            style="italic",
        )
        ax.text(
            tx + trig_w / 2, trig_y + trig_h * 0.16, action,
            ha="center", va="center", fontsize=8.5, color=edge,
            family="monospace",
        )

    # Dotted feedback edges from "Audit driver" down to triggers,
    # and from triggers up to the "Claim-status JSON".
    drv_bottom = (drv_x + drv_w / 2, drv_y)
    out_bottom = (out_x + out_w / 2, out_y)
    for tx in trig_xs:
        # Driver -> trigger (downward)
        ax.annotate(
            "", xy=(tx + trig_w / 2, trig_y + trig_h),
            xytext=drv_bottom,
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.22,head_length=0.26",
                color="#999999", lw=1.0, ls=(0, (3, 2)), mutation_scale=8,
                shrinkA=4, shrinkB=4,
                connectionstyle="arc3,rad=-0.05",
            ),
            zorder=0,
        )
        # Trigger -> output (upward)
        ax.annotate(
            "", xy=out_bottom,
            xytext=(tx + trig_w / 2, trig_y + trig_h),
            arrowprops=dict(
                arrowstyle="-|>,head_width=0.22,head_length=0.26",
                color="#999999", lw=1.0, ls=(0, (3, 2)), mutation_scale=8,
                shrinkA=4, shrinkB=4,
                connectionstyle="arc3,rad=0.10",
            ),
            zorder=0,
        )

    # Section labels
    ax.text(
        0.02, 0.93, "Runtime contract",
        ha="left", va="center", fontsize=11.5, fontweight="bold",
        color=C_INK,
    )
    ax.text(
        0.02, 0.88,
        "Each declared claim names its required evidence. The driver opens those files at audit time, "
        "verifies asset integrity, and downgrades the claim if any of the three triggers below fire.",
        ha="left", va="center", fontsize=9.5, color=C_GRAY, style="italic",
    )
    ax.text(
        0.02, 0.40, "Downgrade triggers (each fires automatically; reported in the failure_reason field of the audit JSON)",
        ha="left", va="center", fontsize=9.5, fontweight="bold", color=C_INK,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    render()
