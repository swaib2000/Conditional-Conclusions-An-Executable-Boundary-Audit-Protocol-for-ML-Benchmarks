#!/usr/bin/env python3
"""Render a flowchart-style boundary-audit claim ladder for the three reference
benchmarks side by side.

Output: figs/claim_ladder_status.pdf

Inputs:
  runs/audits/oneforecast_audit.json
  runs/audits/weatherbench2_audit.json
  runs/audits/chaosbench_audit.json

Each benchmark is rendered as a vertical pipeline: asset-status banner at the
top, then four level cards (L0 Infrastructure, L1 Controlled, L2 Within-
benchmark, L3 Cross-benchmark) connected by chevron arrows. Each card shows
the claim count at that level and a one-line summary; empty levels are
shown as muted "no claims at this level" cards. The OneForecast asset banner
is the visual headline of the figure.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figs" / "claim_ladder_status.pdf"

BENCHMARKS = [
    ("OneForecast", "runs/audits/oneforecast_audit.json"),
    ("WeatherBench 2", "runs/audits/weatherbench2_audit.json"),
    ("ChaosBench", "runs/audits/chaosbench_audit.json"),
    ("HELM-Lite", "runs/audits/helm_lite_audit.json"),
    ("RB ImageNet-C", "runs/audits/robustbench_imagenetc_audit.json"),
]

# Okabe-Ito CVD-safe palette
C_GREEN = "#2e8b57"
C_GREEN_FILL = "#d6efe1"
C_AMBER = "#e69f00"
C_AMBER_FILL = "#fdebcc"
C_RED = "#d55e00"
C_RED_FILL = "#fbe1d2"
C_GRAY = "#9e9e9e"
C_GRAY_FILL = "#ececec"
C_TEXT = "#1a1a1a"
C_INK = "#2c2c2c"

STATUS_COLOR = {
    "supported":   (C_GREEN, C_GREEN_FILL),
    "partial":     (C_AMBER, C_AMBER_FILL),
    "unsupported": (C_RED,   C_RED_FILL),
    "unknown":     (C_GRAY,  C_GRAY_FILL),
}

LEVEL_LABEL = {
    0: ("L0", "Infrastructure",     "official path executable"),
    1: ("L1", "Controlled",         "primary-slice ordering"),
    2: ("L2", "Within-benchmark",   "extra slices of same benchmark"),
    3: ("L3", "Cross-benchmark",    "transferred to a 2nd benchmark"),
}


def load_payload(path: Path) -> dict:
    return json.loads(path.read_text())


def claims_by_level(payload: dict) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {0: [], 1: [], 2: [], 3: []}
    for c in payload["claims"]["rows"]:
        out.setdefault(c["level"], []).append(c)
    return out


def panel_status_color(by_level: dict[int, list[dict]]) -> tuple[str, str]:
    """Aggregate panel border color: green if every claim is supported."""
    flat = [c for cs in by_level.values() for c in cs]
    if not flat:
        return STATUS_COLOR["unknown"]
    if all(c["status"] == "supported" for c in flat):
        return STATUS_COLOR["supported"]
    if any(c["status"] == "unsupported" for c in flat):
        return STATUS_COLOR["unsupported"]
    return STATUS_COLOR["partial"]


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 10.0,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


# --------------------------------------------------------------------------- #
# Drawing primitives                                                          #
# --------------------------------------------------------------------------- #


def draw_rounded_card(
    ax,
    *,
    x: float, y: float, w: float, h: float,
    facecolor: str, edgecolor: str,
    lw: float = 1.2,
    radius: float = 0.05,
    zorder: int = 2,
) -> None:
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=lw, edgecolor=edgecolor, facecolor=facecolor,
        zorder=zorder,
    )
    ax.add_patch(box)


def draw_chevron(ax, *, x: float, y: float, w: float = 0.10, h: float = 0.06,
                 color: str = "#777777") -> None:
    """A short downward chevron arrow between cards."""
    ax.annotate(
        "",
        xy=(x, y - h), xytext=(x, y),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.18,head_length=0.22",
            color=color, lw=1.4, mutation_scale=10,
            shrinkA=0, shrinkB=0,
        ),
        zorder=1,
    )


def draw_panel(ax, name: str, payload: dict) -> None:
    by_level = claims_by_level(payload)
    asset_complete = payload["headline_findings"]["asset_complete_for_official_path"]
    missing = payload["headline_findings"].get("missing_official_assets", [])

    # Coordinate system: x in [0, 1], y in [0, 1] from bottom to top.
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ("top", "right", "left", "bottom"):
        ax.spines[sp].set_visible(False)

    # ---- Panel title -------------------------------------------------------
    ax.text(
        0.5, 0.965, name,
        ha="center", va="top",
        fontsize=14, fontweight="bold", color=C_TEXT,
        transform=ax.transAxes,
    )

    # ---- Asset-boundary banner --------------------------------------------
    banner_y = 0.86
    banner_h = 0.06
    if asset_complete:
        banner_top = "asset boundary: complete"
        banner_bot = ""
        banner_edge, banner_fill = C_GREEN, C_GREEN_FILL
    else:
        miss_str = ", ".join(missing) if missing else "see audit JSON"
        banner_top = "asset boundary: missing"
        banner_bot = miss_str
        banner_edge, banner_fill = C_RED, C_RED_FILL
    # Slightly taller banner for the two-line case.
    eff_h = banner_h + (0.02 if banner_bot else 0.0)
    draw_rounded_card(
        ax, x=0.04, y=banner_y - (0.02 if banner_bot else 0.0),
        w=0.92, h=eff_h,
        facecolor=banner_fill, edgecolor=banner_edge,
        lw=1.6 if not asset_complete else 1.0,
        radius=0.02,
    )
    if banner_bot:
        ax.text(
            0.5, banner_y + eff_h / 2 - 0.018 + 0.005,
            banner_top,
            ha="center", va="center", fontsize=9.5,
            color=banner_edge, fontweight="bold",
        )
        ax.text(
            0.5, banner_y + eff_h / 2 - 0.018 - 0.022,
            banner_bot,
            ha="center", va="center", fontsize=8.5,
            color=banner_edge, family="monospace",
        )
    else:
        ax.text(
            0.5, banner_y + eff_h / 2, banner_top,
            ha="center", va="center", fontsize=9.5,
            color=banner_edge,
            family="monospace",
        )

    # ---- Four level cards (L0 -> L1 -> L2 -> L3) ---------------------------
    n_levels = 4
    top = banner_y - 0.045          # below banner with chevron room
    bottom_margin = 0.08            # leave room for footer
    available = top - bottom_margin
    chevron_h = 0.025
    card_h = (available - chevron_h * (n_levels - 1)) / n_levels

    for i, level in enumerate((0, 1, 2, 3)):
        y_top = top - i * (card_h + chevron_h)
        y_bot = y_top - card_h
        x = 0.06; w = 0.88

        cs = by_level.get(level, [])
        if not cs:
            edge, fill = STATUS_COLOR["unknown"]
            label_color = C_GRAY
            level_color = C_GRAY
            primary = "no claims at this level"
            count_text = "0"
        else:
            statuses = [c["status"] for c in cs]
            if all(s == "supported" for s in statuses):
                edge, fill = STATUS_COLOR["supported"]
            elif any(s == "unsupported" for s in statuses):
                edge, fill = STATUS_COLOR["unsupported"]
            else:
                edge, fill = STATUS_COLOR["partial"]
            label_color = C_INK
            level_color = edge
            primary = LEVEL_LABEL[level][2]
            count_text = f"{len(cs)}"

        # Card
        draw_rounded_card(
            ax, x=x, y=y_bot, w=w, h=card_h,
            facecolor=fill, edgecolor=edge, lw=1.2, radius=0.02,
        )
        # Level chip on the left
        chip_w = 0.12
        draw_rounded_card(
            ax, x=x + 0.012, y=y_bot + (card_h - 0.07) / 2,
            w=chip_w, h=0.07,
            facecolor="white", edgecolor=level_color, lw=1.2, radius=0.014,
        )
        ax.text(
            x + 0.012 + chip_w / 2, y_bot + card_h / 2,
            LEVEL_LABEL[level][0],
            ha="center", va="center",
            fontsize=10, fontweight="bold", color=level_color,
        )
        # Level name (right of chip, top half)
        text_x = x + chip_w + 0.040
        ax.text(
            text_x, y_bot + card_h * 0.66, LEVEL_LABEL[level][1],
            ha="left", va="center", fontsize=10, fontweight="bold",
            color=label_color,
        )
        # Subtitle (bottom half)
        ax.text(
            text_x, y_bot + card_h * 0.30, primary,
            ha="left", va="center", fontsize=8.5, style="italic",
            color=label_color,
        )
        # Claim count badge on the right
        badge_x = x + w - 0.075
        badge_w = 0.06
        badge_h = 0.07
        draw_rounded_card(
            ax, x=badge_x, y=y_bot + (card_h - badge_h) / 2,
            w=badge_w, h=badge_h,
            facecolor=edge, edgecolor=edge, lw=0, radius=0.012,
        )
        ax.text(
            badge_x + badge_w / 2, y_bot + card_h / 2, count_text,
            ha="center", va="center", fontsize=11.5, fontweight="bold",
            color="white",
        )

        # Chevron between this card and the next
        if i < n_levels - 1:
            draw_chevron(
                ax, x=0.5, y=y_bot - 0.005, w=0.04, h=chevron_h - 0.003,
                color="#9a9a9a",
            )

    # ---- Footer summary ----------------------------------------------------
    n_supported = sum(
        1 for cs in by_level.values() for c in cs if c["status"] == "supported"
    )
    n_total = sum(len(cs) for cs in by_level.values())
    asset_str = "asset-complete" if asset_complete else "asset-incomplete"
    asset_color = C_GREEN if asset_complete else C_RED
    ax.text(
        0.5, 0.04,
        f"{n_supported}/{n_total} claims supported   ·   ",
        ha="right", va="center", fontsize=9, color=C_INK, fontweight="bold",
    )
    ax.text(
        0.5, 0.04, asset_str,
        ha="left", va="center", fontsize=9,
        color=asset_color, fontweight="bold", family="monospace",
    )


def render() -> None:
    configure_style()

    fig, axes = plt.subplots(1, 5, figsize=(18.0, 6.0))
    for ax, (name, rel_path) in zip(axes, BENCHMARKS):
        payload = load_payload(ROOT / rel_path)
        draw_panel(ax, name, payload)

    # ---- Shared legend --------------------------------------------------- #
    legend_handles = [
        mpatches.Patch(facecolor=C_GREEN_FILL, edgecolor=C_GREEN, label="claims supported"),
        mpatches.Patch(facecolor=C_AMBER_FILL, edgecolor=C_AMBER, label="claims partial"),
        mpatches.Patch(facecolor=C_RED_FILL,   edgecolor=C_RED,   label="claims unsupported  /  asset gap"),
        mpatches.Patch(facecolor=C_GRAY_FILL,  edgecolor=C_GRAY,  label="no claims at this level"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center", ncol=4, frameon=False,
        bbox_to_anchor=(0.5, -0.005), fontsize=9.5,
    )

    fig.suptitle(
        "Boundary Audit: Claim Ladder Status by Benchmark",
        fontsize=14, fontweight="bold", y=1.0,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.965))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300, bbox_inches="tight")
    fig.savefig(OUT.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    render()
