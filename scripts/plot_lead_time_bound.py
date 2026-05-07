#!/usr/bin/env python3
"""Render the lead-time metric-flip bound figure.

Output: figs/lead_time_bound.pdf

Inputs:
  runs/lead_time_sweep/lead_time_sweep.json
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "lead_time_sweep" / "lead_time_sweep.json"
OUT = ROOT / "figs" / "lead_time_bound.pdf"

MODEL_STYLE = {
    "graphcast":   {"color": "#1f4ec3", "linestyle": "-",  "marker": "o", "label": "GraphCast"},
    "persistence": {"color": "#444444", "linestyle": "--", "marker": "s", "label": "Persistence"},
    "climatology": {"color": "#c1373a", "linestyle": ":",  "marker": "^", "label": "Climatology"},
}

FLIP_LO_DAYS = 5.0
FLIP_HI_DAYS = 10.0


def load_data() -> dict:
    return json.loads(SRC.read_text())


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

    data = load_data()
    results = data["results"]
    leads_days = np.array([r["lead_hours"] / 24.0 for r in results], dtype=float)

    series = {m: {"agg": [], "tail": []} for m in MODEL_STYLE}
    for r in results:
        rows_by_model = {row["model"]: row for row in r.get("rows", [])}
        for m in MODEL_STYLE:
            row = rows_by_model.get(m)
            series[m]["agg"].append(row["aggregate_rmse"] if row else np.nan)
            series[m]["tail"].append(row["tail_rmse"] if row else np.nan)

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(6.5, 5.5), sharex=True, gridspec_kw={"hspace": 0.18}
    )

    # Flip-region shading
    for ax in (ax_top, ax_bot):
        ax.axvspan(FLIP_LO_DAYS, FLIP_HI_DAYS, color="#fff0c2", alpha=0.7, zorder=0)

    # Lines
    for m, style in MODEL_STYLE.items():
        ax_top.plot(
            leads_days, series[m]["agg"],
            color=style["color"], linestyle=style["linestyle"], marker=style["marker"],
            markersize=5, linewidth=1.6, label=style["label"], zorder=3,
        )
        ax_bot.plot(
            leads_days, series[m]["tail"],
            color=style["color"], linestyle=style["linestyle"], marker=style["marker"],
            markersize=5, linewidth=1.6, label=style["label"], zorder=3,
        )

    # Axis configuration
    for ax in (ax_top, ax_bot):
        ax.set_xscale("log")
        ax.set_xlim(0.2, 12.0)
        ax.grid(True, which="both", linestyle=":", linewidth=0.4, color="#bbbbbb", zorder=1)

    ax_top.set_ylabel("Aggregate RMSE")
    ax_top.set_title(
        "Lead-time bound on the metric-sensitivity flip "
        "(WB2 window 2020-07-01 to 2020-07-31)",
        pad=8,
    )
    ax_bot.set_ylabel("Tail-RMSE (top 10\\% severity)")
    ax_bot.set_xlabel("Forecast lead (days)")

    # Tick labels at the evaluated leads
    ax_bot.set_xticks(leads_days)
    ax_bot.set_xticklabels([f"{d:.2g}" for d in leads_days])
    ax_bot.minorticks_off()

    # Spearman annotations under each x tick (use a secondary line of text)
    spearmans = [r.get("spearman_agg_vs_tail", float("nan")) for r in results]
    for d, sp in zip(leads_days, spearmans):
        ax_bot.annotate(
            f"$\\rho$={sp:.2f}",
            xy=(d, 0), xycoords=("data", "axes fraction"),
            xytext=(0, -32), textcoords="offset points",
            ha="center", va="top", fontsize=7.5, color="#444",
        )

    # "flip region" label on the top subplot, tucked above the band
    ax_top.text(
        np.sqrt(FLIP_LO_DAYS * FLIP_HI_DAYS),  # geometric centre of the log band
        0.92, "flip region",
        transform=ax_top.get_xaxis_transform(),
        ha="center", va="top", fontsize=8.5, color="#a06700", style="italic",
    )

    # Bottom annotation: tail winner = climatology @ 10d
    last_idx = -1
    last_d = leads_days[last_idx]
    last_clim = series["climatology"]["tail"][last_idx]
    last_gc = series["graphcast"]["tail"][last_idx]
    ax_bot.annotate(
        "tail winner: climatology",
        xy=(last_d, last_clim),
        xytext=(last_d * 0.55, last_clim * 1.20),
        ha="center", va="bottom", fontsize=8.5, color="#1a1a1a",
        arrowprops=dict(
            arrowstyle="->", color="#1a1a1a", lw=0.9,
            connectionstyle="arc3,rad=-0.18",
        ),
    )
    ax_bot.annotate(
        "(GraphCast still wins aggregate RMSE here)",
        xy=(last_d, last_gc),
        xytext=(last_d * 0.55, last_gc * 0.65),
        ha="center", va="top", fontsize=7.5, color="#555",
        arrowprops=dict(
            arrowstyle="->", color="#888", lw=0.7,
            connectionstyle="arc3,rad=0.18",
        ),
    )

    # Single shared legend at the top right of the top subplot
    ax_top.legend(
        loc="upper left",
        frameon=False, fontsize=8.5, handlelength=2.5,
    )

    fig.tight_layout(rect=(0, 0.02, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    render()
