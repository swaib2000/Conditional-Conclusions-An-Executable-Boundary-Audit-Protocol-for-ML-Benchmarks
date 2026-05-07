#!/usr/bin/env python3
"""Sweep forecast lead time on a single WB2 window to find the metric-flip lead.

For a fixed window (default: 2020-07-01 .. 2020-07-15) and a fixed model
(default: GraphCast), evaluate aggregate RMSE and tail RMSE at lead times
{6h, 1d, 3d, 5d, 10d}. Compare GraphCast against persistence and climatology
at each lead. Report the per-lead Spearman rank correlation between the
aggregate-RMSE ordering and the tail-RMSE ordering, and flag the lead at
which the two orderings first diverge.

This experiment quantifies the bound stated in the paper: the metric flip
emerges at longer leads, not at synoptic 6-hour leads. Output:

- ``runs/lead_time_sweep/lead_time_sweep.json``
- ``runs/lead_time_sweep/lead_time_sweep.csv``
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "lead_time_sweep"

ERA5_240x121_ZARR = (
    "gs://weatherbench2/datasets/era5/"
    "1959-2022-6h-240x121_equiangular_with_poles_conservative.zarr"
)
GRAPHCAST_ZARR = (
    "gs://weatherbench2/datasets/graphcast/2020/"
    "date_range_2019-11-16_2021-02-01_12_hours-"
    "240x121_equiangular_with_poles_conservative.zarr"
)
VARS = ["10m_u_component_of_wind", "mean_sea_level_pressure"]
LEADS_HOURS = [6, 24, 72, 120, 240]


def open_zarr(url: str):
    import gcsfs
    import xarray as xr
    fs = gcsfs.GCSFileSystem(token="anon")
    return xr.open_zarr(fs.get_mapper(url.replace("gs://", "")), chunks=None, decode_timedelta=True)


def aggregate_rmse(p, t):
    d = p.astype(np.float64) - t.astype(np.float64)
    return float(np.sqrt(np.mean(d * d)))


def tail_mask(t, q=0.9):
    means = t.mean(axis=(0, 2, 3))
    stds = t.std(axis=(0, 2, 3))
    stds = np.where(stds < 1e-6, 1.0, stds)
    sev = np.max(np.abs((t - means[None, :, None, None]) / stds[None, :, None, None]), axis=1)
    return sev >= float(np.quantile(sev, q))


def tail_rmse(p, t, mask):
    d = p.astype(np.float64) - t.astype(np.float64)
    return float(np.sqrt(np.mean(d.transpose(0, 2, 3, 1)[mask] ** 2)))


def evaluate(name, pred, target, mask):
    return {
        "model": name,
        "n_forecasts": int(target.shape[0]),
        "aggregate_rmse": aggregate_rmse(pred, target),
        "tail_rmse": tail_rmse(pred, target, mask),
    }


def spearman(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) < 2:
        return float("nan")
    a_rank = np.argsort(np.argsort(a)).astype(np.float64) + 1
    b_rank = np.argsort(np.argsort(b)).astype(np.float64) + 1
    a_rank -= a_rank.mean()
    b_rank -= b_rank.mean()
    den = float(np.sqrt((a_rank ** 2).sum() * (b_rank ** 2).sum()))
    return float((a_rank * b_rank).sum() / den) if den > 0 else float("nan")


def run_lead(start: str, end: str, lead_hours: int, climatology: np.ndarray) -> dict:
    import pandas as pd
    truth_ds = open_zarr(ERA5_240x121_ZARR).sel(time=slice(start, end))[VARS]
    truth = np.stack(
        [truth_ds[v].values.astype(np.float32) for v in VARS], axis=1
    )
    truth_times = pd.to_datetime(truth_ds.time.values)
    target_offset = lead_hours // 6
    if truth.shape[0] <= target_offset:
        raise RuntimeError(f"window too short for lead {lead_hours}h")
    target = truth[target_offset:]
    target_times = truth_times[target_offset:]
    init_times = target_times - pd.to_timedelta(lead_hours, unit="h")
    persistence_pred = truth[: -target_offset]

    mask = tail_mask(target)
    rows = [
        evaluate("persistence", persistence_pred, target, mask),
        evaluate(
            "climatology",
            np.broadcast_to(climatology[None, :, :, :], target.shape).copy(),
            target,
            mask,
        ),
    ]

    # GraphCast at this lead
    pred_dt = pd.to_timedelta(lead_hours, unit="h")
    gc = open_zarr(GRAPHCAST_ZARR)
    available = pd.to_datetime(gc.time.values)
    in_mask = np.asarray(init_times.isin(available))
    if not in_mask.any():
        return {"lead_hours": lead_hours, "rows": rows, "graphcast": "no overlap"}
    gc_sub = gc.sel(time=init_times[in_mask].values, prediction_timedelta=pred_dt)[VARS]
    gc_arr = np.stack([gc_sub[v].values.astype(np.float32) for v in VARS], axis=1)
    gc_target = target[in_mask]
    gc_mask = tail_mask(gc_target)
    rows.append(evaluate("graphcast", gc_arr, gc_target, gc_mask))

    agg_scores = [r["aggregate_rmse"] for r in rows]
    tail_scores = [r["tail_rmse"] for r in rows]
    return {
        "lead_hours": lead_hours,
        "n_models": len(rows),
        "rows": rows,
        "agg_winner": rows[int(np.argmin(agg_scores))]["model"],
        "tail_winner": rows[int(np.argmin(tail_scores))]["model"],
        "spearman_agg_vs_tail": spearman(agg_scores, tail_scores),
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2020-07-01")
    p.add_argument("--end", default="2020-07-31")
    p.add_argument("--leads-hours", nargs="*", type=int, default=LEADS_HOURS)
    p.add_argument("--out-dir", type=Path, default=RUNS)
    p.add_argument("--out-suffix", default="",
                   help="Optional suffix appended to output filenames (e.g. '_2020_01' to avoid overwriting the default 2020-07 sweep).")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[lead-sweep] window {args.start}..{args.end}")
    clim = open_zarr(ERA5_240x121_ZARR).sel(time=slice("2010-01-01", "2018-12-31"))[VARS]
    climatology = np.stack(
        [clim[v].mean("time").values.astype(np.float32) for v in VARS], axis=0
    )

    results = []
    for lead in args.leads_hours:
        print(f"  lead {lead}h ({lead/24:.1f}d)")
        out = run_lead(args.start, args.end, lead, climatology)
        results.append(out)
        if "rows" in out and out["rows"]:
            for r in out["rows"]:
                print(
                    f"    {r['model']:14} agg={r['aggregate_rmse']:.2f} "
                    f"tail={r['tail_rmse']:.2f}"
                )
            if "spearman_agg_vs_tail" in out:
                print(
                    f"    winners: agg={out['agg_winner']} tail={out['tail_winner']} "
                    f"spearman={out['spearman_agg_vs_tail']:.3f}"
                )

    summary = {
        "schema": "lead_time_sweep/v1",
        "window_start": args.start,
        "window_end": args.end,
        "leads_hours": args.leads_hours,
        "results": results,
    }
    out_json = args.out_dir / f"lead_time_sweep{args.out_suffix}.json"
    out_json.write_text(json.dumps(summary, indent=2, default=float))

    # CSV: one row per (lead, model)
    csv_rows = []
    for r in results:
        for row in r.get("rows", []):
            csv_rows.append(
                {
                    "lead_hours": r["lead_hours"],
                    "lead_days": r["lead_hours"] / 24.0,
                    "spearman_agg_vs_tail": r.get("spearman_agg_vs_tail"),
                    "agg_winner": r.get("agg_winner"),
                    "tail_winner": r.get("tail_winner"),
                    **row,
                }
            )
    if csv_rows:
        out_csv = args.out_dir / f"lead_time_sweep{args.out_suffix}.csv"
        with out_csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
            w.writeheader()
            for row in csv_rows:
                w.writerow(row)
    print(f"[lead-sweep] wrote {out_json}")


if __name__ == "__main__":
    main()
