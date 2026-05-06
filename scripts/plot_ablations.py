#!/usr/bin/env python3
"""Render 8 ablation / diagnostic figures for the appendix.

All figures are pure post-processing of existing JSONs/CSVs in runs/ — no new
compute. Outputs land in figs/ablations/.

Run: python scripts/plot_ablations.py
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "figs" / "ablations"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Okabe-Ito CVD-safe palette
C_BLUE = "#0072b2"
C_VERMILLION = "#d55e00"
C_ORANGE = "#e69f00"
C_GREEN = "#009e73"
C_PURPLE = "#cc79a7"
C_SKY = "#56b4e9"
C_GRAY = "#888888"


def configure() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
        }
    )


def save(fig, name: str) -> None:
    fig.savefig(OUT_DIR / f"{name}.pdf")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=200)
    plt.close(fig)
    print(f"  wrote figs/ablations/{name}.pdf")


# --------------------------------------------------------------------------- #
# Figure A1 — Effect-size decay across data fractions                          #
# --------------------------------------------------------------------------- #
def plot_effect_size_decay() -> None:
    src = ROOT / "runs" / "real_data_scaling_summary.json"
    d = json.loads(src.read_text())
    fracs = sorted((int(k) for k in d.keys()))
    rmse_gain = [d[str(f)]["effect_size"]["rmse_rel_gain_pct"] for f in fracs]
    tail_gain = [d[str(f)]["effect_size"]["extreme_rel_gain_pct"] for f in fracs]

    fig, ax = plt.subplots(figsize=(5.0, 3.0))
    ax.plot(fracs, rmse_gain, marker="o", color=C_BLUE, label="Aggregate RMSE", lw=1.4)
    ax.plot(fracs, tail_gain, marker="s", color=C_VERMILLION, label="Extreme-event RMSE", lw=1.4)
    for f, r, t in zip(fracs, rmse_gain, tail_gain):
        ax.annotate(f"{r:.1f}%", (f, r), textcoords="offset points", xytext=(0, 7),
                    ha="center", fontsize=7.5, color=C_BLUE)
        ax.annotate(f"{t:.1f}%", (f, t), textcoords="offset points", xytext=(0, -12),
                    ha="center", fontsize=7.5, color=C_VERMILLION)
    ax.set_xlabel("Data fraction (\\%)")
    ax.set_ylabel("Relative gain of full over coarse (\\%)")
    ax.set_title("Effect-size decay across data fractions")
    ax.set_xticks(fracs)
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.5)
    ax.legend(loc="upper right", frameon=False)
    save(fig, "effect_size_decay")


# --------------------------------------------------------------------------- #
# Figure A2 — Per-seed RMSE distribution by fraction (paired)                  #
# --------------------------------------------------------------------------- #
def plot_per_seed_distribution() -> None:
    src = ROOT / "runs" / "bootstrap_ci_summary.json"
    d = json.loads(src.read_text())
    rows = d["per_seed_rows"]
    by_frac: dict[int, dict[str, list[float]]] = defaultdict(lambda: {"full": [], "coarse": []})
    for r in rows:
        f = int(r["fraction"])
        by_frac[f]["full"].append(r["rmse_full"])
        by_frac[f]["coarse"].append(r["rmse_coarse"])
    fracs = sorted(by_frac.keys())

    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    width = 8.0
    for i, f in enumerate(fracs):
        full = by_frac[f]["full"]
        coarse = by_frac[f]["coarse"]
        bp1 = ax.boxplot(
            full, positions=[f - width / 4], widths=width / 2.5,
            patch_artist=True, showfliers=False, zorder=3,
        )
        bp2 = ax.boxplot(
            coarse, positions=[f + width / 4], widths=width / 2.5,
            patch_artist=True, showfliers=False, zorder=3,
        )
        for patch in bp1["boxes"]:
            patch.set_facecolor(C_BLUE); patch.set_alpha(0.55); patch.set_edgecolor(C_BLUE)
        for patch in bp2["boxes"]:
            patch.set_facecolor(C_VERMILLION); patch.set_alpha(0.55); patch.set_edgecolor(C_VERMILLION)
        # Overlay points
        ax.scatter([f - width / 4] * len(full), full, color=C_BLUE, s=14, zorder=4)
        ax.scatter([f + width / 4] * len(coarse), coarse, color=C_VERMILLION, s=14, zorder=4)
    ax.set_xticks(fracs)
    ax.set_xticklabels([f"{f}\\%" for f in fracs])
    ax.set_xlabel("Data fraction")
    ax.set_ylabel("Aggregate RMSE")
    ax.set_title("Per-seed RMSE distribution at each data fraction")
    legend_handles = [
        mpl.patches.Patch(color=C_BLUE, alpha=0.55, label="Full"),
        mpl.patches.Patch(color=C_VERMILLION, alpha=0.55, label="Coarse upsample"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", frameon=False)
    ax.grid(True, axis="y", color="#dddddd", linewidth=0.5)
    save(fig, "per_seed_distribution")


# --------------------------------------------------------------------------- #
# Figure A3 — Asset-availability matrix across the three benchmarks            #
# --------------------------------------------------------------------------- #
def plot_asset_matrix() -> None:
    benchmarks = [
        ("OneForecast", "runs/audits/oneforecast_audit.json"),
        ("WeatherBench 2", "runs/audits/weatherbench2_audit.json"),
        ("ChaosBench", "runs/audits/chaosbench_audit.json"),
    ]
    avail_color = {
        "public": C_GREEN,
        "private": C_VERMILLION,
        "derived": C_ORANGE,
        "missing": C_VERMILLION,
    }
    rows_per_bench: list[tuple[str, list[tuple[str, str]]]] = []
    for name, path in benchmarks:
        d = json.loads((ROOT / path).read_text())
        items = [(a["name"], a["availability"]) for a in d["assets"]["rows"]]
        rows_per_bench.append((name, items))

    n = len(benchmarks)
    max_assets = max(len(items) for _, items in rows_per_bench)
    fig, axes = plt.subplots(1, n, figsize=(2.7 * n + 0.4, 0.45 * max_assets + 0.6))
    if n == 1:
        axes = [axes]
    for ax, (bench_name, items) in zip(axes, rows_per_bench):
        for i, (asset_name, avail) in enumerate(items):
            y = len(items) - 1 - i
            color = avail_color.get(avail, C_GRAY)
            ax.add_patch(
                mpl.patches.Rectangle(
                    (0, y - 0.4), 1.0, 0.8,
                    facecolor=color, alpha=0.85, edgecolor="white", lw=0.5,
                )
            )
            ax.text(0.5, y, asset_name, va="center", ha="center", fontsize=7.0,
                    color="white", family="monospace")
        ax.set_xlim(0, 1.0)
        ax.set_ylim(-0.6, len(items) - 0.4)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ("top", "right", "left", "bottom"):
            ax.spines[sp].set_visible(False)
        ax.set_title(bench_name, pad=4)
    legend = [
        mpl.patches.Patch(color=C_GREEN, label="public"),
        mpl.patches.Patch(color=C_ORANGE, label="derived"),
        mpl.patches.Patch(color=C_VERMILLION, label="private / missing"),
    ]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
    fig.suptitle("Asset availability per benchmark (rows = declared assets)",
                 fontsize=10, y=1.0)
    save(fig, "asset_availability_matrix")


# --------------------------------------------------------------------------- #
# Figure A4 — Per-variable RMSE comparison (u10 vs msl)                        #
# --------------------------------------------------------------------------- #
def plot_per_variable_rmse() -> None:
    src = ROOT / "runs" / "additional_axis_variable_seed0.json"
    d = json.loads(src.read_text())
    rows = d["rows"]
    variables = [r["variable"] for r in rows]
    full_vals = [r["full_rmse"] for r in rows]
    coarse_vals = [r["coarse_upsample_rmse"] for r in rows]
    rel_gain = [r["rel_gain_pct"] for r in rows]

    fig, axes = plt.subplots(
        1, 2, figsize=(7.4, 3.4),
        gridspec_kw={"wspace": 0.32, "top": 0.82, "bottom": 0.18},
    )
    x = np.arange(len(variables))
    w = 0.34

    # ---- Left panel: paired RMSE bars ------------------------------------- #
    ax = axes[0]
    bars_full = ax.bar(
        x - w / 2, full_vals, w, label="Full",
        color=C_BLUE, alpha=0.92, edgecolor="white", linewidth=0.8,
    )
    bars_coarse = ax.bar(
        x + w / 2, coarse_vals, w, label="Coarse upsample",
        color=C_VERMILLION, alpha=0.92, edgecolor="white", linewidth=0.8,
    )
    y_top = max(max(full_vals), max(coarse_vals)) * 1.22
    ax.set_ylim(0, y_top)
    for i, (fv, cv) in enumerate(zip(full_vals, coarse_vals)):
        ax.text(i - w / 2, fv + y_top * 0.02, f"{fv:.2f}",
                ha="center", va="bottom", fontsize=8.5, color=C_BLUE, fontweight="bold")
        ax.text(i + w / 2, cv + y_top * 0.02, f"{cv:.2f}",
                ha="center", va="bottom", fontsize=8.5, color=C_VERMILLION, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([v.upper() for v in variables], fontsize=10)
    ax.set_ylabel("RMSE", fontsize=10)
    ax.set_title(f"Per-variable RMSE  (data {d['data_frac']}%, seed {d['seed']})",
                 fontsize=10, pad=8)
    # Legend below the title, outside the bar area, so it never collides
    # with the bar value labels.
    ax.legend(
        frameon=False, loc="upper center",
        bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=9,
        handlelength=1.4, columnspacing=1.6,
    )
    ax.grid(True, axis="y", color="#e6e6e6", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    # ---- Right panel: relative-gain bars --------------------------------- #
    ax = axes[1]
    ax.bar(
        x, rel_gain, 0.55,
        color=C_GREEN, alpha=0.92, edgecolor="white", linewidth=0.8,
    )
    y_top_r = max(rel_gain) * 1.22
    ax.set_ylim(0, y_top_r)
    for i, g in enumerate(rel_gain):
        ax.text(i, g + y_top_r * 0.025, f"{g:.1f}%",
                ha="center", va="bottom", fontsize=9.5, color="#1a1a1a", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels([v.upper() for v in variables], fontsize=10)
    ax.set_ylabel("Relative gain of full over coarse (%)", fontsize=10)
    ax.set_title("Variable-level effect heterogeneity", fontsize=10, pad=8)
    ax.grid(True, axis="y", color="#e6e6e6", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)

    save(fig, "per_variable_rmse")


# --------------------------------------------------------------------------- #
# Figure A5 — Lead-time sweep: per-model RMSE and Tail-RMSE                    #
# --------------------------------------------------------------------------- #
def plot_lead_time_trajectories() -> None:
    src = ROOT / "runs" / "lead_time_sweep" / "lead_time_sweep.json"
    d = json.loads(src.read_text())
    leads = d["leads_hours"]
    leads_d = [h / 24.0 for h in leads]
    by_model_rmse: dict[str, list[float]] = defaultdict(list)
    by_model_tail: dict[str, list[float]] = defaultdict(list)
    for entry in d["results"]:
        for r in entry.get("rows", []):
            by_model_rmse[r["model"]].append(r["aggregate_rmse"])
            by_model_tail[r["model"]].append(r["tail_rmse"])

    color_for = {"persistence": C_GRAY, "climatology": C_ORANGE, "graphcast": C_BLUE,
                 "panguweather": C_PURPLE, "hres": C_GREEN}
    label_for = {"persistence": "persistence", "climatology": "climatology",
                 "graphcast": "GraphCast", "panguweather": "PanguWeather", "hres": "HRES"}
    # Stable model order so the two panels render with the same legend order
    model_order = ["graphcast", "persistence", "climatology", "panguweather", "hres"]
    models_present = [m for m in model_order if m in by_model_rmse]

    fig, axes = plt.subplots(
        1, 2, figsize=(7.6, 3.4),
        gridspec_kw={"wspace": 0.30, "top": 0.84, "bottom": 0.24},
    )

    handles_for_legend = []
    for m in models_present:
        line0, = axes[0].plot(
            leads_d, by_model_rmse[m],
            marker="o", markersize=6.5, lw=1.7, alpha=0.95,
            color=color_for.get(m, C_GRAY),
            markeredgecolor="white", markeredgewidth=0.9,
            label=label_for.get(m, m),
        )
        axes[1].plot(
            leads_d, by_model_tail[m],
            marker="o", markersize=6.5, lw=1.7, alpha=0.95,
            color=color_for.get(m, C_GRAY),
            markeredgecolor="white", markeredgewidth=0.9,
        )
        handles_for_legend.append(line0)

    for ax, ylabel, title in (
        (axes[0], "Aggregate RMSE", "Aggregate-RMSE trajectory"),
        (axes[1], "Tail RMSE",      "Tail-RMSE trajectory"),
    ):
        ax.set_xscale("log")
        ax.set_xlabel("Forecast lead (days)", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.grid(True, color="#e6e6e6", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        # Explicit ticks at the actual sweep leads, with day-suffix labels
        ax.set_xticks(leads_d)
        ax.set_xticklabels([f"{ld:g} d" for ld in leads_d])
        ax.minorticks_off()

    # Shared y-axis range: use the maximum across both panels so the
    # two trajectories are directly comparable on the same scale (the
    # aggregate-RMSE panel deliberately has empty headroom because tail
    # RMSE is naturally larger-scale).
    y_max = max(
        max(v for vs in by_model_rmse.values() for v in vs),
        max(v for vs in by_model_tail.values() for v in vs),
    ) * 1.05
    for ax in axes:
        ax.set_ylim(0, y_max)

    # Single shared legend below both panels: identical order, larger font,
    # ncol = number of models so it occupies one row only.
    fig.legend(
        handles=handles_for_legend,
        labels=[label_for.get(m, m) for m in models_present],
        loc="lower center", bbox_to_anchor=(0.5, -0.02),
        ncol=len(models_present), frameon=False, fontsize=10,
        handlelength=2.0, columnspacing=2.0,
    )
    save(fig, "lead_time_trajectories")


# --------------------------------------------------------------------------- #
# Figure A6 — ChaosBench per-lead margin (top-1 vs top-2)                      #
# --------------------------------------------------------------------------- #
def plot_chaosbench_margin() -> None:
    src = ROOT / "runs" / "chaosbench_auxiliary" / "chaosbench_metric_sensitivity_by_lead.csv"
    rows = list(csv.DictReader(open(src)))
    leads = [int(r["lead_index"]) for r in rows]
    metrics = ["rmse", "sdiv", "sres"]
    models = ["persistence", "ecmwf", "graphcast", "panguweather", "fourcastnetv2"]
    # For each metric, compute |top1_score - top2_score| per lead (using "*_score" cols)
    margins: dict[str, list[float]] = {m: [] for m in metrics}
    for r in rows:
        for metric in metrics:
            scores = [float(r[f"{metric}_{model}_score"]) for model in models]
            scores.sort(reverse=True)  # higher score = better in ChaosBench
            margins[metric].append(scores[0] - scores[1])
    fig, ax = plt.subplots(figsize=(6.6, 2.8))
    for metric, color, label in (
        ("rmse", C_BLUE, "RMSE"),
        ("sdiv", C_GREEN, "SpecDiv"),
        ("sres", C_VERMILLION, "SpecRes"),
    ):
        ax.plot(leads, margins[metric], lw=1.2, color=color, marker="o", ms=3, label=label)
    ax.set_xlabel("Forecast lead index (1--44)")
    ax.set_ylabel("Top-1 minus top-2 score margin")
    ax.set_title("ChaosBench per-lead winning margin by metric family")
    ax.grid(True, color="#dddddd", linewidth=0.5)
    ax.legend(frameon=False, loc="best")
    save(fig, "chaosbench_margin")


# --------------------------------------------------------------------------- #
# Figure A7 — Implementation-stack ablation: fallback vs DGL                   #
# --------------------------------------------------------------------------- #
def plot_implementation_robustness() -> None:
    src = ROOT / "runs" / "fallback_vs_dgl_comparison.json"
    d = json.loads(src.read_text())
    stacks = ["fallback", "dgl"]
    full_rmse = [d[s]["full_rmse"] for s in stacks]
    coarse_rmse = [d[s]["coarse_rmse"] for s in stacks]
    full_tail = [d[s]["full_extreme_rmse"] for s in stacks]
    coarse_tail = [d[s]["coarse_extreme_rmse"] for s in stacks]

    fig, axes = plt.subplots(
        1, 2, figsize=(7.4, 3.4),
        gridspec_kw={"wspace": 0.30, "top": 0.84, "bottom": 0.22},
    )
    x = np.arange(len(stacks))
    w = 0.34

    def _panel(ax, fulls, coarses, ylabel, title):
        bars_f = ax.bar(
            x - w / 2, fulls, w, color=C_BLUE, alpha=0.92,
            edgecolor="white", linewidth=0.8, label="Full",
        )
        bars_c = ax.bar(
            x + w / 2, coarses, w, color=C_VERMILLION, alpha=0.92,
            edgecolor="white", linewidth=0.8, label="Coarse",
        )
        y_top = max(max(fulls), max(coarses)) * 1.22
        ax.set_ylim(0, y_top)
        for i, (fv, cv) in enumerate(zip(fulls, coarses)):
            ax.text(i - w / 2, fv + y_top * 0.02, f"{fv:.2f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_BLUE)
            ax.text(i + w / 2, cv + y_top * 0.02, f"{cv:.2f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_VERMILLION)
        ax.set_xticks(x)
        ax.set_xticklabels([s.upper() for s in stacks], fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=10.5, pad=8)
        ax.grid(True, axis="y", color="#e6e6e6", linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        return bars_f, bars_c

    bars_f, bars_c = _panel(
        axes[0], full_rmse, coarse_rmse,
        "Aggregate RMSE", "Implementation stack — Aggregate RMSE",
    )
    _panel(
        axes[1], full_tail, coarse_tail,
        "Extreme-event RMSE", "Implementation stack — Tail RMSE",
    )

    # Single shared legend below both panels.
    fig.legend(
        handles=[bars_f, bars_c], labels=["Full", "Coarse upsample"],
        loc="lower center", bbox_to_anchor=(0.5, -0.02),
        ncol=2, frameon=False, fontsize=10,
        handlelength=1.4, columnspacing=2.4,
    )
    save(fig, "implementation_robustness")


# --------------------------------------------------------------------------- #
# Figure A8 — Cross-slice flip heatmap                                         #
# --------------------------------------------------------------------------- #
def plot_cross_slice_flip_heatmap() -> None:
    src = ROOT / "runs" / "cross_slice_multi_validation.json"
    d = json.loads(src.read_text())
    rows = d["rows"]
    slice_ids = []
    cells = []
    for r in rows:
        loc = r.get("location", "?")
        season = r.get("season", "?")
        sid = f"{loc.lower().replace(' ', '_')}_{season}"
        slice_ids.append(sid)
        agg_full_better = bool(r.get("full_better_rmse"))
        tail_full_better = bool(r.get("full_better_extreme"))
        cells.append((agg_full_better, tail_full_better,
                      r.get("delta_rmse_full_minus_coarse", 0.0),
                      r.get("delta_extreme_rmse_full_minus_coarse", 0.0)))
    n = len(slice_ids)
    fig, ax = plt.subplots(figsize=(5.6, 0.44 * n + 0.9))
    cell_w = 1.0
    for i, (sid, (agg_w, tail_w, dagg, dtail)) in enumerate(zip(slice_ids, cells)):
        y = n - 1 - i
        for j, (won, delta, label) in enumerate((
            (agg_w, dagg, "Aggregate"), (tail_w, dtail, "Tail"))):
            color = C_BLUE if won else C_VERMILLION
            ax.add_patch(mpl.patches.Rectangle(
                (j * cell_w, y - 0.4), cell_w * 0.95, 0.8,
                facecolor=color, alpha=0.85, edgecolor="white", lw=0.6))
            ax.text(j * cell_w + cell_w / 2, y, "full wins" if won else "coarse wins",
                    ha="center", va="center", fontsize=7.5, color="white")
        ax.text(-0.05, y, sid, ha="right", va="center", fontsize=8.0, family="monospace")
    ax.set_xlim(-0.04, 2 * cell_w + 0.02)
    ax.set_ylim(-0.6, n - 0.4)
    ax.set_xticks([cell_w / 2, cell_w + cell_w / 2])
    ax.set_xticklabels(["Aggregate RMSE", "Tail RMSE"])
    ax.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Cross-slice winners: full vs coarse upsample (constructed shift slices)")
    legend = [
        mpl.patches.Patch(color=C_BLUE, alpha=0.85, label="full wins"),
        mpl.patches.Patch(color=C_VERMILLION, alpha=0.85, label="coarse wins"),
    ]
    ax.legend(handles=legend, loc="lower center", ncol=2, frameon=False,
              bbox_to_anchor=(0.5, -0.18))
    save(fig, "cross_slice_flip_heatmap")


def main() -> None:
    configure()
    plot_effect_size_decay()
    plot_per_seed_distribution()
    plot_asset_matrix()
    plot_per_variable_rmse()
    plot_lead_time_trajectories()
    plot_chaosbench_margin()
    plot_implementation_robustness()
    plot_cross_slice_flip_heatmap()


if __name__ == "__main__":
    main()
