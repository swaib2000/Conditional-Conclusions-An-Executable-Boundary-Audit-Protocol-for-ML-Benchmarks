#!/usr/bin/env python3
"""Plot main paper figures for the NeurIPS E&D submission."""

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figs"
SUMMARY_JSON = ROOT / "runs" / "real_data_scaling_summary.json"
AXIS_CSV = ROOT / "runs" / "additional_axis_variable_seed0.csv"
CROSS_SLICE_JSON = ROOT / "runs" / "cross_slice_validation.json"
RUNTIME_JSON = ROOT / "runs" / "runtime_cost_comparison.json"

FULL_COLOR = "#1d4e89"
COARSE_COLOR = "#b2432f"
ACCENT_GOLD = "#c48a2c"
ACCENT_GREEN = "#2f7f62"
TEXT_DARK = "#1c1c1c"
GRID_COLOR = "#d8d8d8"
SPINE_COLOR = "#7f7f7f"
PANEL_BG = "#fcfcfb"


def configure_style():
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "dejavuserif",
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 0.8,
            "axes.facecolor": PANEL_BG,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "xtick.color": TEXT_DARK,
            "ytick.color": TEXT_DARK,
            "text.color": TEXT_DARK,
            "axes.labelcolor": TEXT_DARK,
            "legend.fontsize": 9.5,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_summary():
    with open(SUMMARY_JSON, encoding="utf-8") as handle:
        return json.load(handle)


def load_cross_slice():
    with open(CROSS_SLICE_JSON, encoding="utf-8") as handle:
        return json.load(handle)


def load_runtime():
    with open(RUNTIME_JSON, encoding="utf-8") as handle:
        return json.load(handle)


def aggregate(summary, variant: str, metric_key: str):
    xs, means, stds = [], [], []
    for frac in sorted(summary, key=lambda x: int(x)):
        payload = summary[frac][variant]
        xs.append(int(frac))
        means.append(payload[f"{metric_key}_mean"])
        stds.append(payload[f"{metric_key}_std"])
    return np.array(xs), np.array(means), np.array(stds)


def style_axes(ax, grid_axis="y"):
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.tick_params(length=3.5, width=0.8)
    ax.grid(axis=grid_axis, color=GRID_COLOR, linestyle="-", linewidth=0.8, alpha=0.7)
    ax.set_axisbelow(True)


def save_figure(fig, filename):
    for ext in ["pdf", "png"]:
        fig.savefig(FIG_DIR / f"{filename}.{ext}", dpi=320)
    plt.close(fig)


def make_line_plot(summary, metric_key, ylabel, filename):
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    tick_positions = None
    plotted = []
    for variant, color, label, marker in [
        ("full", FULL_COLOR, "Full regional modeling", "o"),
        ("coarse_upsample", COARSE_COLOR, "Coarse upsampling", "s"),
    ]:
        xs, means, stds = aggregate(summary, variant, metric_key)
        tick_positions = xs
        ax.fill_between(xs, means - stds, means + stds, color=color, alpha=0.12, linewidth=0)
        line = ax.errorbar(
            xs,
            means,
            yerr=stds,
            marker=marker,
            markersize=6.5,
            linewidth=2.4,
            capsize=0,
            color=color,
            label=label,
            zorder=3,
        )
        plotted.append((xs[-1], means[-1], label, color))
    style_axes(ax, grid_axis="both")
    ax.set_xticks(tick_positions)
    ax.set_xlabel("Available initial conditions used (%)")
    ax.set_ylabel(ylabel)
    ax.margins(x=0.05)
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(ymin, ymax + 0.06 * (ymax - ymin))
    for xval, yval, label, color in plotted:
        ax.annotate(
            label,
            (xval, yval),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=color,
            fontweight="semibold",
        )
    fig.tight_layout()
    save_figure(fig, filename)


def make_stability_plot(summary):
    fracs = [int(f) for f in sorted(summary, key=lambda x: int(x))]
    positions = np.arange(len(fracs))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for variant, color, shift, label, hatch in [
        ("full", FULL_COLOR, -width / 2, "Full regional modeling", ""),
        ("coarse_upsample", COARSE_COLOR, width / 2, "Coarse upsampling", "//"),
    ]:
        _, _, rmse_std = aggregate(summary, variant, "rmse")
        bars = ax.bar(
            positions + shift,
            rmse_std,
            width=width,
            color=color,
            alpha=0.92,
            edgecolor="white",
            linewidth=0.8,
            hatch=hatch,
            label=label,
            zorder=3,
        )
        for bar in bars:
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.005,
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=color,
            )
    ax.set_xticks(positions)
    ax.set_xticklabels([str(f) for f in fracs])
    ax.set_xlabel("Available initial conditions used (%)")
    ax.set_ylabel("RMSE std across seeds")
    style_axes(ax, grid_axis="y")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_figure(fig, "stability_rmse_std")


def add_box(ax, xy, width, height, title, body, facecolor, edgecolor="#333333"):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        linewidth=1.3,
        edgecolor=edgecolor,
        facecolor=facecolor,
    )
    ax.add_patch(patch)
    ax.text(x + 0.018, y + height - 0.04, title, fontsize=10.2, fontweight="bold", va="top", color=TEXT_DARK)
    ax.text(x + 0.018, y + height - 0.095, body, fontsize=8.3, va="top", linespacing=1.34, color="#333333")
    return patch


def connect_boxes(ax, start, end):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=1.2,
        color="#6b6b6b",
        connectionstyle="arc3,rad=0.0",
    )
    ax.add_patch(arrow)


def make_provenance_map():
    fig, ax = plt.subplots(figsize=(10.4, 6.1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(0.03, 0.965, "Benchmark Provenance and Evidence Map", fontsize=16, fontweight="bold", va="top")
    ax.text(
        0.03,
        0.925,
        "The paper combines public assets, controlled local subsets, and clearly labeled derived artifacts.\n"
        "Arrows indicate how each evidence layer supports a narrower, reviewer-safe claim.",
        fontsize=9.5,
        color="#4b4b4b",
        va="top",
    )

    add_box(
        ax,
        (0.05, 0.64),
        0.26,
        0.22,
        "Official Public Global Assets",
        "Source:\nHugging Face OneForecast release\n\nAssets:\n- global test 2020.h5\n- global checkpoint\n- mean/std\n\nSupports:\nOfficial global reproduction",
        "#dbe8f5",
        edgecolor=FULL_COLOR,
    )
    add_box(
        ax,
        (0.37, 0.64),
        0.26,
        0.22,
        "Public Regional Asset Gap",
        "Documented but not publicly exposed:\n- regional test 2020.h5\n- regional train/valid HDF5 files\n\nImplication:\nNo asset-complete public regional benchmark",
        "#fbe8d8",
        edgecolor=ACCENT_GOLD,
    )
    add_box(
        ax,
        (0.69, 0.64),
        0.26,
        0.22,
        "Local Regional Proxy",
        "Built from official global 2020.h5\nvia deterministic bilinear crop/upsample\n\nSupports:\nPipeline feasibility only\nNot official benchmark evidence",
        "#efe0f9",
        edgecolor="#7c57a1",
    )
    add_box(
        ax,
        (0.05, 0.33),
        0.26,
        0.22,
        "Local Structured Real Subset",
        "Files:\n- global/test/real_subset.h5\n- regional/test/real_subset.h5\n\nSupports:\nMain full vs coarse scaling study\n(10, 25, 50, 75, 100%; 3 seeds)",
        "#e3f3e1",
        edgecolor=ACCENT_GREEN,
    )
    add_box(
        ax,
        (0.37, 0.33),
        0.26,
        0.22,
        "Constructed Cross-Slice Shift Set",
        "Open-Meteo-derived seasonal slice\nwith matched repository layout\n\nSupports:\nMetric-sensitive shift analysis\n(primary vs cross-slice)",
        "#f9efc7",
        edgecolor="#9a7b20",
    )
    add_box(
        ax,
        (0.69, 0.33),
        0.26,
        0.22,
        "Official-Stack Validation",
        "DGL ordering-preservation check\n+ official global GPU execution\n\nSupports:\nImplementation robustness\nand public-path realism",
        "#dff0ec",
        edgecolor="#2d7d6c",
    )
    add_box(
        ax,
        (0.22, 0.055),
        0.54,
        0.18,
        "Final Claim Boundary",
        "Scientifically supported claim:\nIn the publicly reproducible OneForecast setting, regional-vs-coarse conclusions are metric-sensitive,\n"
        "and exact public regional reproduction is blocked by missing regional benchmark assets.",
        "#eef1f4",
        edgecolor="#58616a",
    )

    connect_boxes(ax, (0.31, 0.75), (0.37, 0.75))
    connect_boxes(ax, (0.63, 0.75), (0.69, 0.75))
    connect_boxes(ax, (0.18, 0.64), (0.18, 0.55))
    connect_boxes(ax, (0.50, 0.64), (0.50, 0.55))
    connect_boxes(ax, (0.82, 0.64), (0.82, 0.55))
    connect_boxes(ax, (0.18, 0.33), (0.38, 0.235))
    connect_boxes(ax, (0.50, 0.33), (0.50, 0.235))
    connect_boxes(ax, (0.82, 0.33), (0.62, 0.235))

    fig.tight_layout()
    save_figure(fig, "benchmark_provenance_evidence_map")


def make_shift_divergence_plot(summary, cross_slice):
    primary_full_rmse = summary["25"]["full"]["rmse_mean"]
    primary_coarse_rmse = summary["25"]["coarse_upsample"]["rmse_mean"]
    primary_full_ext = summary["25"]["full"]["extreme_rmse_mean"]
    primary_coarse_ext = summary["25"]["coarse_upsample"]["extreme_rmse_mean"]

    points = [
        ("Primary slice", primary_full_rmse - primary_coarse_rmse, primary_full_ext - primary_coarse_ext, "#1f77b4"),
        (
            "Cross-slice shift",
            cross_slice["metrics"]["rmse"] - cross_slice["baseline"]["metrics"]["rmse"],
            cross_slice["metrics"]["extreme_rmse"] - cross_slice["baseline"]["metrics"]["extreme_rmse"],
            "#d62728",
        ),
    ]

    fig, ax = plt.subplots(figsize=(6.1, 4.8))
    ax.axhline(0, color="#707070", linewidth=1.1, zorder=1)
    ax.axvline(0, color="#707070", linewidth=1.1, zorder=1)
    ax.axvspan(-1.0, 0, color="#edf5ee", alpha=0.8, zorder=0)
    ax.axhspan(-2.5, 0, color="#edf5ee", alpha=0.45, zorder=0)
    ax.axvspan(0, 0.5, color="#fbede8", alpha=0.8, zorder=0)

    for label, xval, yval, color in points:
        ax.scatter([xval], [yval], s=170, color=color, edgecolor="white", linewidth=1.0, zorder=4)
        ax.annotate(
            label,
            (xval, yval),
            textcoords="offset points",
            xytext=(10, 8 if yval >= 0 else -15),
            fontsize=9.5,
            color=color,
            fontweight="semibold",
        )

    ax.set_xlabel("Aggregate RMSE delta: full - coarse")
    ax.set_ylabel("Extreme-event RMSE delta: full - coarse")
    ax.set_title("Metric Divergence Under Shift")
    style_axes(ax, grid_axis="both")
    ax.set_xlim(-0.9, 0.35)
    ax.set_ylim(-2.8, 0.4)
    ax.text(-0.86, -2.55, "Full better on both metrics", fontsize=8.7, color="#365a3f")
    ax.text(0.03, -2.55, "Aggregate flips,\nbut extreme-event still favors full", fontsize=8.7, color="#7d4535")
    legend_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=FULL_COLOR, markeredgecolor="white", markersize=9, label="Primary slice"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COARSE_COLOR, markeredgecolor="white", markersize=9, label="Cross-slice shift"),
    ]
    ax.legend(handles=legend_handles, loc="upper right")
    fig.tight_layout()
    save_figure(fig, "metric_divergence_under_shift")


def make_runtime_plot(runtime_payload):
    rows = runtime_payload["rows"]
    modes = [row["mode"].replace("_", " ").title() for row in rows]
    hours = [row["wall_clock_hours"] for row in rows]
    step = [row["avg_step_time_sec"] for row in rows]
    memory = [row["peak_gpu_memory_mb"] for row in rows]

    x = np.arange(len(modes))
    width = 0.34
    fig, (ax_time, ax_mem) = plt.subplots(1, 2, figsize=(9.0, 4.2), gridspec_kw={"width_ratios": [1.4, 1.0]})

    b1 = ax_time.bar(x - width / 2, hours, width=width, color=FULL_COLOR, alpha=0.95, label="Wall-clock (h)")
    b2 = ax_time.bar(x + width / 2, step, width=width, color=ACCENT_GOLD, alpha=0.92, label="Avg step time (s)")
    b3 = ax_mem.bar(x, memory, width=0.42, color=ACCENT_GREEN, alpha=0.92, label="Peak GPU memory (MB)")

    ax_time.set_xticks(x)
    ax_time.set_xticklabels(modes)
    ax_time.set_ylabel("Runtime scale")
    ax_time.set_title("Time Cost")
    style_axes(ax_time, grid_axis="y")

    ax_mem.set_xticks(x)
    ax_mem.set_xticklabels(modes)
    ax_mem.set_ylabel("Peak GPU memory (MB)")
    ax_mem.set_title("Memory Footprint")
    style_axes(ax_mem, grid_axis="y")

    for bars, ax, fmt in [(b1, ax_time, "{:.1f}h"), (b2, ax_time, "{:.3f}s"), (b3, ax_mem, "{:.0f}")]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                fmt.format(height),
                (bar.get_x() + bar.get_width() / 2, height),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=8.3,
                color=TEXT_DARK,
            )

    fig.suptitle("Runtime and Feasibility of the Regional Proxy Long Runs", fontsize=14, fontweight="bold", y=1.02)
    fig.legend(
        handles=[
            Line2D([0], [0], color=FULL_COLOR, linewidth=8, label="Wall-clock"),
            Line2D([0], [0], color=ACCENT_GOLD, linewidth=8, label="Avg step time"),
            Line2D([0], [0], color=ACCENT_GREEN, linewidth=8, label="Peak GPU memory"),
        ],
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.tight_layout()
    save_figure(fig, "runtime_feasibility_regional_proxy")


def make_variable_plot():
    if not AXIS_CSV.exists():
        return
    with open(AXIS_CSV, encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    labels = [row["variable"] for row in rows]
    full = [float(row["full_rmse"]) for row in rows]
    coarse = [float(row["coarse_upsample_rmse"]) for row in rows]
    positions = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.bar(positions - width / 2, full, width=width, color=FULL_COLOR, label="Full regional modeling")
    ax.bar(positions + width / 2, coarse, width=width, color=COARSE_COLOR, label="Coarse upsampling")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Variable")
    ax.set_ylabel("RMSE")
    style_axes(ax, grid_axis="y")
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_figure(fig, "variable_rmse_axis_seed0")


def main():
    configure_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    summary = load_summary()
    cross_slice = load_cross_slice()
    runtime_payload = load_runtime()
    make_provenance_map()
    make_line_plot(summary, "rmse", "RMSE", "rmse_vs_data_fraction")
    make_line_plot(summary, "extreme_rmse", "Extreme-event RMSE", "extreme_error_vs_data_fraction")
    make_stability_plot(summary)
    make_shift_divergence_plot(summary, cross_slice)
    make_runtime_plot(runtime_payload)
    make_variable_plot()


if __name__ == "__main__":
    main()
