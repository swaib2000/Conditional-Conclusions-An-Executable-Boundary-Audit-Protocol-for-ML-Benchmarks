#!/usr/bin/env python3
"""Render the controlled-sweep figure with bootstrap CI bands.

Output: figs/scaling_sweep_with_ci.pdf

Inputs:
  runs/real_data_scaling_summary.json   (full / coarse mean RMSE per fraction)
  runs/bootstrap_ci_summary.json        (pooled bootstrap CIs per fraction)

Layout: two subplots side by side, sharing x.
  Left:  per-arm aggregate RMSE vs data fraction with bootstrap CI bands.
  Right: paired (full - coarse) delta vs fraction, with bootstrap CI band and
         a horizontal reference at 0; perm_p annotation per fraction.

Replaces fig:rmse / fig:extreme / fig:stability with one CI-bracketed figure.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCALING = ROOT / "runs" / "real_data_scaling_summary.json"
BOOTSTRAP = ROOT / "runs" / "bootstrap_ci_summary.json"
OUT = ROOT / "figs" / "scaling_sweep_with_ci.pdf"

ARM_STYLE = {
    "full":   {"color": "#1f4ec3", "marker": "o", "label": "Full regional"},
    "coarse": {"color": "#c1373a", "marker": "s", "label": "Coarse upsample"},
}

DELTA_COLOR = "#5d3a8e"
ZERO_COLOR = "#444"


def load_data():
    scaling = json.loads(SCALING.read_text())
    bootstrap = json.loads(BOOTSTRAP.read_text())
    fractions = sorted(int(k) for k in bootstrap["pooled_by_fraction"].keys())
    pooled = bootstrap["pooled_by_fraction"]
    return scaling, pooled, fractions


def render() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )

    scaling, pooled, fractions = load_data()
    fractions_arr = np.array(fractions, dtype=float)

    # Per-arm series with CI bands
    full_rmse = np.array([pooled[str(f)]["rmse_full_ci"]["rmse"] for f in fractions])
    full_lo = np.array([pooled[str(f)]["rmse_full_ci"]["lo"] for f in fractions])
    full_hi = np.array([pooled[str(f)]["rmse_full_ci"]["hi"] for f in fractions])
    coarse_rmse = np.array([pooled[str(f)]["rmse_coarse_ci"]["rmse"] for f in fractions])
    coarse_lo = np.array([pooled[str(f)]["rmse_coarse_ci"]["lo"] for f in fractions])
    coarse_hi = np.array([pooled[str(f)]["rmse_coarse_ci"]["hi"] for f in fractions])

    # Paired delta series
    delta = np.array([pooled[str(f)]["paired_delta_ci"]["delta"] for f in fractions])
    delta_lo = np.array([pooled[str(f)]["paired_delta_ci"]["lo"] for f in fractions])
    delta_hi = np.array([pooled[str(f)]["paired_delta_ci"]["hi"] for f in fractions])
    perm_p = np.array([pooled[str(f)]["perm_test"]["p_value"] for f in fractions])

    fig, (ax_left, ax_right) = plt.subplots(
        1, 2, figsize=(7.0, 3.6), gridspec_kw={"wspace": 0.30}
    )

    # --- Left subplot ------------------------------------------------------ #
    for arm, style in ARM_STYLE.items():
        if arm == "full":
            mean = full_rmse
            lo = full_lo
            hi = full_hi
        else:
            mean = coarse_rmse
            lo = coarse_lo
            hi = coarse_hi
        ax_left.fill_between(
            fractions_arr, lo, hi,
            color=style["color"], alpha=0.18, zorder=2,
        )
        ax_left.plot(
            fractions_arr, mean,
            color=style["color"], marker=style["marker"], markersize=5,
            linewidth=1.6, label=style["label"], zorder=3,
        )

    ax_left.set_xlabel("Data fraction (%)")
    ax_left.set_ylabel("Aggregate RMSE")
    ax_left.set_title("Per-arm RMSE with bootstrap 95% CI")
    ax_left.set_xticks(fractions_arr)
    ax_left.set_xticklabels([f"{int(f)}" for f in fractions_arr])
    ax_left.grid(True, axis="y", linestyle=":", linewidth=0.4, color="#bbbbbb", zorder=1)
    ax_left.legend(loc="upper right", frameon=False, fontsize=8.5)

    # --- Right subplot ----------------------------------------------------- #
    ax_right.fill_between(
        fractions_arr, delta_lo, delta_hi,
        color=DELTA_COLOR, alpha=0.20, zorder=2,
    )
    ax_right.plot(
        fractions_arr, delta,
        color=DELTA_COLOR, marker="o", markersize=5, linewidth=1.6,
        label="Full $-$ coarse (paired)", zorder=3,
    )
    ax_right.axhline(0, color=ZERO_COLOR, linewidth=0.8, linestyle="-", zorder=2)

    # perm_p text per fraction. Highlight the 100% point because its CI
    # crosses zero -- that's the headline downgrade.
    for f, d_hi, d_lo, p in zip(fractions_arr, delta_hi, delta_lo, perm_p):
        crosses_zero = (d_lo < 0 < d_hi)
        color = "#b00020" if crosses_zero else "#222"
        weight = "bold" if crosses_zero else "normal"
        # Place text just above the upper CI bound; for very small distances
        # nudge upward from the higher of (0, d_hi).
        y_anchor = max(d_hi, 0.0) + 0.06
        ax_right.annotate(
            f"$p$={p:.3f}",
            xy=(f, y_anchor),
            ha="center", va="bottom", fontsize=7.5,
            color=color, weight=weight,
        )

    # Annotate the 100% point with a callout that its CI crosses zero.
    if delta_lo[-1] < 0 < delta_hi[-1]:
        ax_right.annotate(
            "CI crosses 0\n(downgraded)",
            xy=(fractions_arr[-1], 0),
            xytext=(fractions_arr[-1] - 22, 0.18),
            ha="center", va="bottom", fontsize=8,
            color="#b00020",
            arrowprops=dict(arrowstyle="->", color="#b00020", lw=0.8,
                            connectionstyle="arc3,rad=0.15"),
        )

    ax_right.set_xlabel("Data fraction (%)")
    ax_right.set_ylabel("Paired RMSE delta (full $-$ coarse)")
    ax_right.set_title("Paired delta with bootstrap 95% CI")
    ax_right.set_xticks(fractions_arr)
    ax_right.set_xticklabels([f"{int(f)}" for f in fractions_arr])
    ax_right.grid(True, axis="y", linestyle=":", linewidth=0.4, color="#bbbbbb", zorder=1)
    # Pad the y-limits to leave room for the perm_p text above the bands
    y_min = float(min(delta_lo.min(), -0.05) - 0.15)
    y_max = float(max(delta_hi.max(), 0.05) + 0.30)
    ax_right.set_ylim(y_min, y_max)
    ax_right.legend(loc="lower right", frameon=False, fontsize=8.5)

    fig.suptitle(
        "Controlled subset: scaling sweep with paired-bootstrap uncertainty",
        fontsize=11, y=1.02,
    )

    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    render()
