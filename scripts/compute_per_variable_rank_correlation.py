#!/usr/bin/env python3
"""Per-variable rank correlation between (u10/msl) and (z500/t850) panels.

For each (window, metric) pair, compute the Spearman rank correlation between
the ordering of the six panel models on the surface variables (u10/msl) and
the ordering on the pressure-level variables (z500/t850).

If they agree (rho near 1), the metric-sensitivity finding is variable-robust.
If they disagree, that is itself a conditional-conclusions result.

Output: runs/expanded_model_panel/per_variable_rank_correlation.json
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SURFACE = ROOT / "runs" / "expanded_model_panel" / "expanded_model_panel_summary.json"
PRESSURE = ROOT / "runs" / "expanded_model_panel" / "expanded_model_panel_pressure_summary.json"
OUT = ROOT / "runs" / "expanded_model_panel" / "per_variable_rank_correlation.json"


def spearman(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n < 2:
        return float("nan")

    def ranks(xs: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: xs[i])
        rk = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                rk[order[k]] = avg
            i = j + 1
        return rk

    ra, rb = ranks(a), ranks(b)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((ra[i] - ma) * (rb[i] - mb) for i in range(n))
    da = sum((ra[i] - ma) ** 2 for i in range(n)) ** 0.5
    db = sum((rb[i] - mb) ** 2 for i in range(n)) ** 0.5
    return float("nan") if da == 0 or db == 0 else num / (da * db)


def collect(path: Path):
    """Return {(window, metric): {model: value}} for aggregate_rmse and tail_rmse."""
    d = json.loads(path.read_text())
    out = {}
    for r in d["rows"]:
        wid = r["window_id"]
        for metric in ("aggregate_rmse", "tail_rmse"):
            out.setdefault((wid, metric), {})[r["model"]] = r[metric]
    return out


def main() -> None:
    surf = collect(SURFACE)
    pres = collect(PRESSURE)

    # Take the intersection of (window, metric) keys actually present in both.
    rows = []
    flips = 0
    for key in sorted(set(surf) & set(pres)):
        wid, metric = key
        models_common = sorted(set(surf[key]) & set(pres[key]))
        a = [surf[key][m] for m in models_common]
        b = [pres[key][m] for m in models_common]
        rho = spearman(a, b)
        # Top-1 winners
        winner_surf = min(models_common, key=lambda m: surf[key][m])
        winner_pres = min(models_common, key=lambda m: pres[key][m])
        flip = winner_surf != winner_pres
        flips += int(flip)
        rows.append({
            "window_id": wid,
            "metric": metric,
            "n_models_common": len(models_common),
            "models_common": models_common,
            "spearman_surface_vs_pressure": rho,
            "winner_on_surface": winner_surf,
            "winner_on_pressure": winner_pres,
            "top1_flip": flip,
        })

    summary = {
        "schema": "per_variable_rank_correlation/v1",
        "surface_panel": str(SURFACE.relative_to(ROOT)),
        "pressure_panel": str(PRESSURE.relative_to(ROOT)),
        "n_comparisons": len(rows),
        "n_top1_flips": flips,
        "rows": rows,
    }
    OUT.write_text(json.dumps(summary, indent=2))
    print(f"wrote {OUT}")
    for r in rows:
        print(f"  {r['window_id']:14s}  {r['metric']:14s}  rho={r['spearman_surface_vs_pressure']:+.3f}  "
              f"surface_winner={r['winner_on_surface']:14s}  pressure_winner={r['winner_on_pressure']:14s}  flip={r['top1_flip']}")


if __name__ == "__main__":
    main()
