#!/usr/bin/env python3
"""Forest plot of paired bootstrap CIs across the expanded model panel.

Output: figs/expanded_panel_forest.pdf

Inputs: runs/audits/expanded_panel_bootstrap.json

Each row is one (window-or-slice, metric) comparison of best vs runner-up.
A row is bold when its 95% CI excludes zero. With the current data every row
is bold, which is itself the punchline.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "runs" / "audits" / "expanded_panel_bootstrap.json"
OUT = ROOT / "figs" / "expanded_panel_forest.pdf"

METRIC_COLOR = {
    "aggregate_rmse": "#1f4ec3",  # blue
    "tail_rmse":      "#d97706",  # orange
}
METRIC_LABEL = {
    "aggregate_rmse": "Aggregate RMSE",
    "tail_rmse":      "Tail-RMSE",
}


def load() -> dict:
    return json.loads(SRC.read_text())


def _pretty_id(rid: str, kind: str) -> str:
    if kind == "slice" and rid.endswith("_real"):
        return rid[: -len("_real")]
    return rid


def collect_rows(payload: dict) -> list[dict]:
    out = []
    for collection_key, id_key in (("windows", "window_id"), ("slices", "slice_id")):
        for entry in payload.get(collection_key, []):
            for metric_key in ("best_vs_runner_up_aggregate", "best_vs_runner_up_tail"):
                m = entry.get(metric_key)
                if not m:
                    continue
                kind = "window" if collection_key == "windows" else "slice"
                out.append(
                    {
                        "row_id": _pretty_id(entry[id_key], kind),
                        "kind": kind,
                        "metric": m["metric"],
                        "best_model": m["best_model"],
                        "runner_up": m["runner_up"],
                        "delta": m["delta"],
                        "delta_lo": m["delta_lo"],
                        "delta_hi": m["delta_hi"],
                        "ci_excludes_zero": bool(m["ci_excludes_zero"]),
                        "perm_p": m["perm_p_value"],
                    }
                )
    return out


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

    rows = collect_rows(load())
    # Group by metric (aggregate first, then tail), then by id within metric.
    metric_order = ["aggregate_rmse", "tail_rmse"]
    rows_sorted = []
    for m in metric_order:
        group = [r for r in rows if r["metric"] == m]
        # Sort within group: windows first, then slices, lexicographic by id.
        group.sort(key=lambda r: (r["kind"], r["row_id"]))
        rows_sorted.extend(group)

    n = len(rows_sorted)
    # Insert a one-row visual gap between aggregate and tail blocks so the
    # Tail-RMSE header has space to breathe.
    first_tail_idx = next(
        (i for i, r in enumerate(rows_sorted) if r["metric"] == "tail_rmse"),
        None,
    )
    gap = 1.0 if first_tail_idx is not None else 0.0

    fig, ax = plt.subplots(figsize=(6.8, 7.5))

    y_positions = []
    cursor = n + gap - 1
    for i in range(n):
        if i == first_tail_idx:
            cursor -= gap  # leave a one-row visual gap
        y_positions.append(cursor)
        cursor -= 1
    y_positions = np.array(y_positions, dtype=float)

    if first_tail_idx is not None:
        y_div = y_positions[first_tail_idx] + (1.0 + gap) / 2.0
        ax.axhline(y_div, color="#bbb", linewidth=0.6, zorder=1)

    # Reference line at delta = 0
    ax.axvline(0, color="#444", linewidth=0.8, zorder=2)

    # Plot each row's CI bar + point
    for y, r in zip(y_positions, rows_sorted):
        color = METRIC_COLOR[r["metric"]]
        ax.hlines(y, r["delta_lo"], r["delta_hi"], color=color, alpha=0.55, linewidth=2.4, zorder=3)
        ax.plot([r["delta"]], [y], marker="o", color=color, markersize=6, zorder=4)

    # Row labels on the left edge
    label_xpad = 0.012
    for y, r in zip(y_positions, rows_sorted):
        # Row label uses backslash-escape for underscores in tex-style would be
        # nice but matplotlib renders them literally with usetex=False; fine.
        label = f"{r['row_id']}  ({METRIC_LABEL[r['metric']]})"
        bold = r["ci_excludes_zero"]
        ax.text(
            -label_xpad, y, label,
            transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=8.5,
            family="monospace",
            color="black",
            weight="bold" if bold else "normal",
        )

    # Right-edge: best_model and perm_p in monospace
    for y, r in zip(y_positions, rows_sorted):
        right_text = f"best={r['best_model']:<11s}  p={r['perm_p']:.4f}"
        ax.text(
            1.012, y, right_text,
            transform=ax.get_yaxis_transform(),
            ha="left", va="center", fontsize=7.8,
            family="monospace", color="#222",
        )

    # Group headers above each block (use axes-relative x so 0.5 is centered)
    n_agg = sum(1 for r in rows_sorted if r["metric"] == "aggregate_rmse")
    if n_agg:
        ax.text(
            0.5, y_positions[0] + 0.7,
            f"Aggregate RMSE  (n = {n_agg})",
            ha="center", va="bottom", fontsize=10,
            color=METRIC_COLOR["aggregate_rmse"], weight="bold",
            transform=ax.transData,
        )
    n_tail = n - n_agg
    if n_tail and first_tail_idx is not None:
        y_header = y_positions[first_tail_idx] + 0.7
        ax.text(
            0.5, y_header,
            f"Tail-RMSE  (n = {n_tail})",
            ha="center", va="bottom", fontsize=10,
            color=METRIC_COLOR["tail_rmse"], weight="bold",
            transform=ax.transData,
        )

    ax.set_ylim(min(y_positions) - 0.6, max(y_positions) + 1.4)
    ax.set_yticks([])
    ax.set_xlabel("Best $-$ runner-up RMSE delta (paired bootstrap, 95\\% CI)")

    # Compute symmetric x-limits with a margin
    deltas = [r["delta_lo"] for r in rows_sorted] + [r["delta_hi"] for r in rows_sorted]
    xmin = min(deltas) - 0.5
    xmax = max(deltas) + 0.5
    # Prefer a slight asymmetry so 0 is visible on the right
    if xmax < 0.3:
        xmax = 0.3
    ax.set_xlim(xmin, xmax)
    ax.grid(True, axis="x", linestyle=":", linewidth=0.4, color="#bbb", zorder=0)

    title = (
        "Expanded-panel bootstrap CIs: "
        f"all {n} (window/slice $\\times$ metric) comparisons exclude 0"
    )
    ax.set_title(title, pad=12)

    legend_handles = [
        mpatches.Patch(color=METRIC_COLOR["aggregate_rmse"], label="Aggregate RMSE"),
        mpatches.Patch(color=METRIC_COLOR["tail_rmse"], label="Tail-RMSE"),
    ]
    fig.legend(
        handles=legend_handles, loc="lower center", frameon=False,
        ncol=2, fontsize=9, bbox_to_anchor=(0.5, -0.005),
    )

    fig.tight_layout(rect=(0.02, 0.04, 1.0, 0.97))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    render()
