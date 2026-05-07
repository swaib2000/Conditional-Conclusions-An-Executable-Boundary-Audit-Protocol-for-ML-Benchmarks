#!/usr/bin/env python3
"""Plot a compact ChaosBench auxiliary winner-by-lead figure."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_JSON = ROOT / "runs" / "chaosbench_auxiliary" / "chaosbench_metric_sensitivity_summary.json"
BY_LEAD_CSV = ROOT / "runs" / "chaosbench_auxiliary" / "chaosbench_metric_sensitivity_by_lead.csv"
FIG_DIR = ROOT / "figs"

MODEL_COLORS = {
    "graphcast": "#1d4e89",
    "ecmwf": "#c48a2c",
    "persistence": "#2f7f62",
    "panguweather": "#8a5fbf",
    "fourcastnetv2": "#b2432f",
}
TEXT_DARK = "#1c1c1c"
GRID_COLOR = "#d8d8d8"
SPINE_COLOR = "#7f7f7f"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 10,
            "text.color": TEXT_DARK,
            "axes.labelcolor": TEXT_DARK,
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_inputs() -> tuple[dict[str, object], list[dict[str, str]]]:
    with SUMMARY_JSON.open() as handle:
        summary = json.load(handle)
    with BY_LEAD_CSV.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    return summary, rows


def build_matrix(rows: list[dict[str, str]]) -> tuple[np.ndarray, list[str]]:
    metrics = ["rmse", "sdiv", "sres"]
    winners = np.zeros((len(metrics), len(rows), 4))
    for metric_idx, metric in enumerate(metrics):
        for lead_idx, row in enumerate(rows):
            color = mpl.colors.to_rgba(MODEL_COLORS[row[f"{metric}_winner"]])
            winners[metric_idx, lead_idx] = color
    return winners, metrics


def plot() -> None:
    configure_style()
    summary, rows = load_inputs()
    matrix, metrics = build_matrix(rows)

    fig, ax = plt.subplots(figsize=(10.2, 2.9))
    ax.imshow(matrix, aspect="auto", interpolation="nearest")

    ax.set_yticks(range(len(metrics)))
    ax.set_yticklabels(["RMSE", "SpecDiv", "SpecRes"])
    lead_count = len(rows)
    xticks = np.arange(0, lead_count, 4)
    ax.set_xticks(xticks)
    ax.set_xticklabels([str(i + 1) for i in xticks])
    ax.set_xlabel("Forecast lead index")
    ax.set_title(
        "ChaosBench Auxiliary: Per-Metric Winner Across 44 Forecast Leads",
        pad=22,
    )

    for x in range(lead_count + 1):
        ax.axvline(x - 0.5, color="white", linewidth=0.35, alpha=0.75, zorder=3)
    for y in range(len(metrics) + 1):
        ax.axhline(y - 0.5, color="white", linewidth=0.8, alpha=0.9, zorder=3)

    divergence = summary["divergence_rates"]
    subtitle = (
        f"RMSE vs SpecDiv diverges on {divergence['rmse_vs_sdiv']*100:.0f}% of leads; "
        f"RMSE vs SpecRes diverges on {divergence['rmse_vs_sres']*100:.0f}% of leads."
    )
    ax.text(
        0.0,
        1.04,
        subtitle,
        transform=ax.transAxes,
        fontsize=9,
        color="#4b4b4b",
        va="bottom",
    )

    legend_handles = [
        Patch(facecolor=MODEL_COLORS[model], edgecolor="none", label=model.replace("fourcastnetv2", "fourcastnetv2"))
        for model in ["graphcast", "ecmwf", "persistence", "panguweather", "fourcastnetv2"]
    ]
    ax.legend(
        handles=legend_handles,
        ncol=5,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.28),
        frameon=False,
        fontsize=8.8,
        columnspacing=1.4,
        handlelength=1.1,
    )

    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(FIG_DIR / f"chaosbench_metric_winners.{ext}", dpi=320, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    plot()
