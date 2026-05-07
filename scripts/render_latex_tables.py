#!/usr/bin/env python3
"""Render LaTeX-formatted summary tables from the audit artifacts.

Outputs (overwritten on each run):
- ``runs/audits/tex/bootstrap_ci_main.tex``         pooled bootstrap CIs by fraction
- ``runs/audits/tex/era5_real_slices.tex``          real ERA5 metric-sensitivity table
- ``runs/audits/tex/chaosbench_rank_matrix.tex``    Spearman matrix
- ``runs/audits/tex/cross_slice_bootstrap.tex``     per-slice CIs

These tables are then \input{}-included from sections/results.tex and
sections/appendix.tex; the values are not duplicated in the .tex source.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDITS = ROOT / "runs" / "audits"
TEX_DIR = AUDITS / "tex"


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def fmt(v: float, decimals: int = 3) -> str:
    if v is None or (isinstance(v, float) and (v != v)):
        return "--"
    return f"{v:.{decimals}f}"


def pretty_slice_id(slice_id: str) -> str:
    if slice_id.endswith("_real"):
        slice_id = slice_id[: -len("_real")]
    return slice_id.replace("_", r"\_")


def write_bootstrap_ci_bca() -> None:
    """Side-by-side percentile vs BCa CIs for the controlled-sweep paired delta."""
    summary = load(ROOT / "runs" / "bootstrap_ci_summary.json")
    rows = summary["pooled_by_fraction"]
    out = []
    out.append("\\begin{tabular}{lccc}")
    out.append("\\toprule")
    out.append(
        "Data Fraction & Percentile 95\\% CI & BCa 95\\% CI & ($z_0$, $\\hat{a}$) \\\\"
    )
    out.append("\\midrule")
    for frac in sorted(rows.keys(), key=int):
        agg = rows[frac]
        pct = agg["paired_delta_ci"]
        bca = agg.get("paired_delta_ci_bca")
        if not bca:
            continue
        out.append(
            f"{frac}\\% & "
            f"[{fmt(pct['lo'])}, {fmt(pct['hi'])}] & "
            f"[{fmt(bca['lo'])}, {fmt(bca['hi'])}] & "
            f"({fmt(bca['z0'], 3)}, {fmt(bca['acceleration'], 3)}) \\\\"
        )
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    (TEX_DIR / "bootstrap_ci_bca.tex").write_text("\n".join(out) + "\n")


def write_bootstrap_ci_main() -> None:
    summary = load(ROOT / "runs" / "bootstrap_ci_summary.json")
    rows = summary["pooled_by_fraction"]
    out = []
    out.append("\\begin{tabular}{lccccc}")
    out.append("\\toprule")
    out.append(
        "Data Fraction & Full RMSE 95\\% CI & Coarse RMSE 95\\% CI & "
        "Paired Delta 95\\% CI & Perm.\\ $p$ & Holm-5 $p$ \\\\"
    )
    out.append("\\midrule")
    for frac in sorted(rows.keys(), key=int):
        agg = rows[frac]
        f = agg["rmse_full_ci"]
        c = agg["rmse_coarse_ci"]
        d = agg["paired_delta_ci"]
        p = agg["perm_test"]["p_value"]
        p_holm = agg["perm_test"].get("p_value_holm_across_fractions", float("nan"))
        out.append(
            f"{frac}\\% & "
            f"{fmt(f['rmse'])} [{fmt(f['lo'])}, {fmt(f['hi'])}] & "
            f"{fmt(c['rmse'])} [{fmt(c['lo'])}, {fmt(c['hi'])}] & "
            f"{fmt(d['delta'])} [{fmt(d['lo'])}, {fmt(d['hi'])}] & "
            f"{fmt(p, 4)} & "
            f"{fmt(p_holm, 4)} \\\\"
        )
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    (TEX_DIR / "bootstrap_ci_main.tex").write_text("\n".join(out) + "\n")


def write_era5_real_slices() -> None:
    path = ROOT / "runs" / "era5_real_slices" / "era5_real_slices_summary.json"
    if not path.exists():
        return
    d = load(path)
    out = []
    out.append("\\begin{tabular}{llrrrrc}")
    out.append("\\toprule")
    out.append(
        "Slice & Location/Season & Persist.\\ RMSE & Blurred RMSE & "
        "Persist.\\ Tail-RMSE & Blurred Tail-RMSE & Metric flip \\\\"
    )
    out.append("\\midrule")
    for r in d["rows"]:
        flip = "\\checkmark" if r["metric_sensitive_divergence"] else ""
        slice_id = pretty_slice_id(r["slice_id"])
        out.append(
            f"\\texttt{{{slice_id}}} & "
            f"{r['location']} / {r['season']} & "
            f"{fmt(r['persistence_aggregate_rmse'], 2)} & "
            f"{fmt(r['blurred_aggregate_rmse'], 2)} & "
            f"{fmt(r['persistence_extreme_event_rmse'], 2)} & "
            f"{fmt(r['blurred_extreme_event_rmse'], 2)} & "
            f"{flip} \\\\"
        )
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    (TEX_DIR / "era5_real_slices.tex").write_text("\n".join(out) + "\n")


def write_chaosbench_rank_matrix() -> None:
    path = AUDITS / "chaosbench_metric_rank.json"
    if not path.exists():
        return
    d = load(path)
    metrics = d["rank_matrix"]["metrics"]
    matrix = d["rank_matrix"]["matrix"]
    winners = d["rank_matrix"]["winners"]
    cols = "l" + "c" * len(metrics)
    out = []
    out.append(f"\\begin{{tabular}}{{{cols}}}")
    out.append("\\toprule")
    out.append(" & " + " & ".join(f"\\textsc{{{m}}}" for m in metrics) + " \\\\")
    out.append("\\midrule")
    for i, mi in enumerate(metrics):
        cells = [fmt(matrix[i][j], 2) for j in range(len(metrics))]
        out.append(f"\\textsc{{{mi}}} & " + " & ".join(cells) + " \\\\")
    out.append("\\midrule")
    out.append(
        "Winner & "
        + " & ".join(f"\\texttt{{{winners[m]}}}" for m in metrics)
        + " \\\\"
    )
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    (TEX_DIR / "chaosbench_rank_matrix.tex").write_text("\n".join(out) + "\n")


def write_cross_slice_bootstrap() -> None:
    path = AUDITS / "cross_slice_bootstrap.json"
    if not path.exists():
        return
    d = load(path)
    out = []
    out.append("\\begin{tabular}{lrrrr}")
    out.append("\\toprule")
    out.append(
        "Slice & Full RMSE 95\\% CI & Coarse RMSE 95\\% CI & "
        "Delta 95\\% CI & Holm $p$ \\\\"
    )
    out.append("\\midrule")
    for r in d["rows"]:
        slice_id = pretty_slice_id(r["slice_id"])
        # Absolute RMSEs are ~5e4 (deterministic-construction baseline);
        # extra decimals are not informative, so we round to integers.
        # The delta is the only value with sub-percent variation worth surfacing.
        out.append(
            f"\\texttt{{{slice_id}}} & "
            f"{fmt(r['rmse_full'], 0)} [{fmt(r['rmse_full_lo'], 0)}, {fmt(r['rmse_full_hi'], 0)}] & "
            f"{fmt(r['rmse_coarse'], 0)} [{fmt(r['rmse_coarse_lo'], 0)}, {fmt(r['rmse_coarse_hi'], 0)}] & "
            f"{fmt(r['delta'], 1)} [{fmt(r['delta_lo'], 1)}, {fmt(r['delta_hi'], 1)}] & "
            f"{fmt(r.get('perm_p_value_holm'), 3)} \\\\"
        )
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    (TEX_DIR / "cross_slice_bootstrap.tex").write_text("\n".join(out) + "\n")


def write_expanded_panel() -> None:
    summary_path = ROOT / "runs" / "expanded_model_panel" / "expanded_model_panel_summary.json"
    if not summary_path.exists():
        return
    d = load(summary_path)
    out = []
    out.append("\\begin{tabular}{llrrr}")
    out.append("\\toprule")
    out.append("Window & Model & $n_{\\text{fc}}$ & Aggregate RMSE & Tail RMSE \\\\")
    out.append("\\midrule")
    last_window = None
    for r in d["rows"]:
        wid = r["window_id"].replace("_", r"\_") if r["window_id"] != last_window else ""
        last_window = r["window_id"]
        out.append(
            f"\\texttt{{{wid}}} & "
            f"\\texttt{{{r['model'].replace('_', chr(92) + '_')}}} & "
            f"{r['n_forecasts']} & "
            f"{fmt(r['aggregate_rmse'], 2)} & "
            f"{fmt(r['tail_rmse'], 2)} \\\\"
        )
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    (TEX_DIR / "expanded_model_panel.tex").write_text("\n".join(out) + "\n")


def write_expanded_panel_rank() -> None:
    rank_path = AUDITS / "expanded_panel_rank.json"
    if not rank_path.exists():
        return
    d = load(rank_path)
    metric_names = d["metric_names"]
    out = []
    out.append("\\begin{tabular}{lccc}")
    out.append("\\toprule")
    out.append(
        "Window & Both metric winners & Spearman$(\\rho)$ & Flip \\\\"
    )
    out.append("\\midrule")
    for wid, mat in d["per_window"].items():
        wid_tex = wid.replace("_", r"\_")
        winners = mat["winners"]
        agg_w = winners.get(metric_names[0], "?").replace("_", r"\_")
        tail_w = winners.get(metric_names[1], "?").replace("_", r"\_")
        spearman = mat["matrix"][0][1] if len(metric_names) >= 2 else float("nan")
        if agg_w == tail_w:
            both = f"\\texttt{{{agg_w}}}"
            flip = "no"
        else:
            both = f"\\texttt{{{agg_w}}} / \\texttt{{{tail_w}}}"
            flip = "yes"
        out.append(
            f"\\texttt{{{wid_tex}}} & "
            f"{both} & "
            f"{fmt(spearman, 3)} & "
            f"{flip} \\\\"
        )
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    (TEX_DIR / "expanded_panel_rank.tex").write_text("\n".join(out) + "\n")


def _spearman(a: list[float], b: list[float]) -> float:
    """Spearman rank correlation (no scipy dependency)."""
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
    if da == 0 or db == 0:
        return float("nan")
    return num / (da * db)


def write_panel_on_local() -> None:
    path = ROOT / "runs" / "expanded_model_panel_local" / "expanded_panel_local_summary.json"
    if not path.exists():
        return
    d = load(path)
    out = []
    out.append("\\begin{tabular}{lcccc}")
    out.append("\\toprule")
    out.append(
        "Slice & Both metric winners & Best $-$ runner-up (agg.) & Spearman$(\\rho)$ & Flip \\\\"
    )
    out.append("\\midrule")
    for sl in d["slices"]:
        sid = pretty_slice_id(sl["slice_id"])
        models = sl.get("models", [])
        agg_vals = [m["aggregate_rmse"] for m in models]
        tail_vals = [m["tail_rmse"] for m in models]
        rho = _spearman(agg_vals, tail_vals)
        # Best minus runner-up on aggregate RMSE (lower is better)
        sorted_agg = sorted(agg_vals)
        delta_agg = sorted_agg[1] - sorted_agg[0] if len(sorted_agg) >= 2 else float("nan")
        agg_w = sl["winner_aggregate"].replace("_", r"\_")
        tail_w = sl["winner_tail"].replace("_", r"\_")
        both = (
            f"\\texttt{{{agg_w}}}"
            if agg_w == tail_w
            else f"\\texttt{{{agg_w}}} / \\texttt{{{tail_w}}}"
        )
        flip = "yes" if sl["metric_flip"] else "no"
        out.append(
            f"\\texttt{{{sid}}} & "
            f"{both} & "
            f"{fmt(delta_agg, 2)} & "
            f"{fmt(rho, 3)} & "
            f"{flip} \\\\"
        )
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    (TEX_DIR / "panel_on_local.tex").write_text("\n".join(out) + "\n")


def write_lead_sweep() -> None:
    path = ROOT / "runs" / "lead_time_sweep" / "lead_time_sweep.json"
    if not path.exists():
        return
    d = load(path)
    out = []
    out.append("\\begin{tabular}{rrrrll}")
    out.append("\\toprule")
    out.append(
        "Lead (h) & Lead (d) & GraphCast RMSE & GraphCast Tail-RMSE & "
        "Aggregate winner & Tail winner \\\\"
    )
    out.append("\\midrule")
    for r in d["results"]:
        if "rows" not in r:
            continue
        gc = next((row for row in r["rows"] if row["model"] == "graphcast"), None)
        if gc is None:
            continue
        out.append(
            f"{r['lead_hours']} & "
            f"{r['lead_hours'] / 24:.1f} & "
            f"{fmt(gc['aggregate_rmse'], 2)} & "
            f"{fmt(gc['tail_rmse'], 2)} & "
            f"\\texttt{{{r.get('agg_winner', '?')}}} & "
            f"\\texttt{{{r.get('tail_winner', '?')}}} \\\\"
        )
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    (TEX_DIR / "lead_sweep.tex").write_text("\n".join(out) + "\n")


def write_expanded_panel_bootstrap() -> None:
    """Pivoted to one row per window/slice with two CI columns side-by-side.

    The original 18-row layout duplicated the constant Best (=graphcast) and
    Runner-up (=pangu) columns and an always-checked "Excludes 0" column.
    Those constants are pulled into the surrounding caption (a single line
    per invariant) and the table is reduced to: window/slice id, aggregate
    delta CI, tail delta CI -- the only varying signals.
    """
    path = AUDITS / "expanded_panel_bootstrap.json"
    if not path.exists():
        return
    d = load(path)
    out = []
    out.append("\\begin{tabular}{lrr}")
    out.append("\\toprule")
    out.append(
        "Window/Slice & Aggregate-RMSE $\\Delta$ CI & Tail-RMSE $\\Delta$ CI \\\\"
    )
    out.append("\\midrule")
    for collection_key, id_key in (("windows", "window_id"), ("slices", "slice_id")):
        for entry in d.get(collection_key, []):
            wid = (
                pretty_slice_id(entry[id_key])
                if id_key == "slice_id"
                else entry[id_key].replace("_", r"\_")
            )
            agg = entry.get("best_vs_runner_up_aggregate")
            tail = entry.get("best_vs_runner_up_tail")
            agg_ci = (
                f"[{fmt(agg['delta_lo'], 2)}, {fmt(agg['delta_hi'], 2)}]"
                if agg else "--"
            )
            tail_ci = (
                f"[{fmt(tail['delta_lo'], 2)}, {fmt(tail['delta_hi'], 2)}]"
                if tail else "--"
            )
            out.append(f"\\texttt{{{wid}}} & {agg_ci} & {tail_ci} \\\\")
    out.append("\\bottomrule")
    out.append("\\end{tabular}")
    (TEX_DIR / "expanded_panel_bootstrap.tex").write_text("\n".join(out) + "\n")


def main() -> None:
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    write_bootstrap_ci_main()
    write_bootstrap_ci_bca()
    write_era5_real_slices()
    write_chaosbench_rank_matrix()
    write_cross_slice_bootstrap()
    write_expanded_panel()
    write_expanded_panel_rank()
    write_panel_on_local()
    write_lead_sweep()
    write_expanded_panel_bootstrap()
    print(f"wrote LaTeX tables to {TEX_DIR}")


if __name__ == "__main__":
    main()
