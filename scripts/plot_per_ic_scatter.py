#!/usr/bin/env python3
"""Per-IC squared-error scatter for the OneForecast controlled sweep.

For each (fraction, seed, IC) triple in the released validation JSONs we
have a per-IC squared-error pair (full, coarse). This script plots them
all on a single (full, coarse) scatter colored by seed, with the y=x
diagonal drawn for reference. Points above the diagonal are "full was
better"; points below are "coarse was better" -- the latter is what the
seed-2 inversion looks like, made visceral.

Output: figs/per_ic_scatter.{pdf,png}
"""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figs" / "per_ic_scatter.pdf"

# Okabe-Ito CVD-safe palette
SEED_COLOR = {0: "#0072b2", 1: "#009e73", 2: "#d55e00"}
FRAC_MARKER = {10: "o", 25: "s", 50: "^", 75: "D", 100: "v"}


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 9.5,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "pdf.fonttype": 42,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    })


def load_pairs() -> list[dict]:
    """Return list of {fraction, seed, ic_idx, full, coarse} dicts."""
    rows = []
    for f in sorted(glob.glob(str(ROOT / "runs" / "real_validation*.json"))):
        name = Path(f).name
        if name == "real_validation_comparison.json":
            continue
        m = re.match(r"real_validation(?:_(\d+))?_seed(\d+)\.json", name)
        if not m:
            continue
        frac = int(m.group(1)) if m.group(1) else 10
        seed = int(m.group(2))
        d = json.loads(Path(f).read_text())
        full = d["metrics"]["per_init_mse"]
        coarse = d["baseline"]["metrics"]["per_init_mse"]
        for i, (uf, uc) in enumerate(zip(full, coarse)):
            rows.append({
                "fraction": frac, "seed": seed, "ic_idx": i,
                "full_se": float(uf), "coarse_se": float(uc),
            })
    return rows


def render() -> None:
    configure_style()
    rows = load_pairs()
    if not rows:
        raise RuntimeError("no per-IC pairs found")

    fig, ax = plt.subplots(figsize=(6.0, 5.4))
    full = np.array([r["full_se"] for r in rows])
    coarse = np.array([r["coarse_se"] for r in rows])
    seeds = np.array([r["seed"] for r in rows])
    fracs = np.array([r["fraction"] for r in rows])

    # Plot points seed by seed for a clean legend.
    for s in (0, 1, 2):
        sel = seeds == s
        if not sel.any():
            continue
        ax.scatter(
            full[sel], coarse[sel],
            c=SEED_COLOR[s], alpha=0.85, s=46,
            edgecolor="white", linewidth=0.7,
            label=f"seed {s}",
            zorder=3,
        )

    # Diagonal y=x with annotation.
    lo = float(min(full.min(), coarse.min()))
    hi = float(max(full.max(), coarse.max()))
    pad = 0.05 * (hi - lo)
    ax_lo, ax_hi = lo - pad, hi + pad
    ax.plot([ax_lo, ax_hi], [ax_lo, ax_hi],
            color="#666666", lw=1.0, ls="--", zorder=1, label="$y = x$ (parity)")

    # Half-plane shading: coarse > full = above, coarse < full = below.
    # Just label them in the margins so the visual story is unambiguous.
    ax.text(
        ax_hi - 0.04 * (ax_hi - ax_lo), ax_lo + 0.04 * (ax_hi - ax_lo),
        "above diagonal:\nfull better than coarse",
        ha="right", va="bottom", fontsize=8.0, color="#444",
        style="italic", zorder=4,
    )
    ax.text(
        ax_lo + 0.04 * (ax_hi - ax_lo), ax_hi - 0.04 * (ax_hi - ax_lo),
        "below diagonal:\ncoarse better than full\n(seed-level inversion)",
        ha="left", va="top", fontsize=8.0, color=SEED_COLOR[2],
        style="italic", zorder=4,
    )

    ax.set_xlim(ax_lo, ax_hi)
    ax.set_ylim(ax_lo, ax_hi)
    ax.set_xlabel("Per-IC squared error -- full regional path", fontsize=10)
    ax.set_ylabel("Per-IC squared error -- coarse upsample", fontsize=10)
    ax.set_title("Per-IC error pairs across the OneForecast controlled sweep",
                 fontsize=11, pad=8)
    ax.grid(True, color="#e6e6e6", linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)
    ax.set_aspect("equal", adjustable="box")

    n_above = int(((coarse > full)).sum())
    n_below = int(((coarse < full)).sum())
    n_total = len(rows)
    by_seed_below = {
        s: int((seeds == s).sum() and ((coarse < full) & (seeds == s)).sum())
        for s in (0, 1, 2)
    }
    legend_title = (
        f"$n=${n_total} per-IC pairs across 5 fractions $\\times$ 3 seeds\n"
        f"above diagonal (full $<$ coarse): {n_above}/{n_total}\n"
        f"below diagonal (coarse $<$ full): {n_below}/{n_total} "
        f"(seed 2: {by_seed_below[2]}, seed 0: {by_seed_below[0]}, seed 1: {by_seed_below[1]})"
    )
    leg = ax.legend(
        loc="upper left", bbox_to_anchor=(1.02, 1.0),
        frameon=True, framealpha=0.95,
        edgecolor="#cccccc", title=legend_title, title_fontsize=8,
        fontsize=9, handlelength=1.4,
    )
    leg.get_title().set_multialignment("left")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")
    print(f"  total pairs: {n_total}")
    print(f"  above diagonal (full better): {n_above}")
    print(f"  below diagonal (coarse better): {n_below}")
    print(f"  by seed (below): seed0={by_seed_below[0]} seed1={by_seed_below[1]} seed2={by_seed_below[2]}")


if __name__ == "__main__":
    render()
