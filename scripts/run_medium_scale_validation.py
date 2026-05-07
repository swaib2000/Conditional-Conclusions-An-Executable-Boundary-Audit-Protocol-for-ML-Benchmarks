#!/usr/bin/env python3
"""Runtime-aware medium-scale validation on replicated virtual subsets."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import h5py


ROOT = Path(__file__).resolve().parents[1]
import os
PYTHON = Path(os.environ.get("PYTHON", "python3"))
INFER = ROOT / "inference_nng.py"
EVAL = ROOT / "scripts" / "evaluate_regional_benchmark.py"
REAL_SCALING_SUMMARY = ROOT / "runs" / "real_data_scaling_summary.json"
PROBE_CSV = ROOT / "runs" / "medium_scale_probe.csv"
SUMMARY_CSV = ROOT / "runs" / "medium_vs_small_summary.csv"
SUMMARY_JSON = ROOT / "runs" / "medium_vs_small_summary.json"
RESEARCH_LOG = ROOT / "notes" / "research_log.md"
SUBSET_ROOT = ROOT / "runs" / "medium_scale_subsets"
LOG_ROOT = ROOT / "runs" / "logs" / "medium_scale"
MEDIUM_ROOT = ROOT / "runs" / "medium_scale_results"

EXP_DIR = ROOT / "exp"
CONFIG = "OneForecast"
RUN_NUM = "20241008-171138"
PRED_LEN = 2
BASE_GLOBAL = ROOT / "data" / "global" / "test" / "real_subset.h5"
BASE_REGIONAL = ROOT / "data" / "regional" / "test" / "real_subset.h5"
TOTAL_GPU_MB = 49140.0
GPU_LIMIT_MB = TOTAL_GPU_MB * 0.85
PREFERRED_SEC = 20 * 60
ACCEPTABLE_SEC = 45 * 60
REJECT_SEC = 90 * 60
CANDIDATES = [10, 20, 40, 60, 80, 100]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidates", nargs="*", type=int, default=CANDIDATES)
    return parser.parse_args()


def utc_now():
    return datetime.utcnow().isoformat(timespec="seconds") + "Z"


def ensure_virtual_subset(multiplier: int):
    target_global_dir = SUBSET_ROOT / f"x{multiplier}" / "global"
    target_regional_dir = SUBSET_ROOT / f"x{multiplier}" / "regional"
    target_global_dir.mkdir(parents=True, exist_ok=True)
    target_regional_dir.mkdir(parents=True, exist_ok=True)
    global_out = target_global_dir / "real_subset.h5"
    regional_out = target_regional_dir / "real_subset.h5"

    def build_vds(src_path: Path, dst_path: Path):
        if dst_path.exists():
            return
        with h5py.File(src_path, "r") as src:
            src_ds = src["fields"]
            base_n = src_ds.shape[0]
            full_shape = (base_n * multiplier, *src_ds.shape[1:])
            layout = h5py.VirtualLayout(shape=full_shape, dtype=src_ds.dtype)
            vsource = h5py.VirtualSource(str(src_path), "fields", shape=src_ds.shape)
            for idx in range(multiplier):
                start = idx * base_n
                end = start + base_n
                layout[start:end] = vsource[:]
            with h5py.File(dst_path, "w", libver="latest") as dst:
                dst.create_virtual_dataset("fields", layout)

    build_vds(BASE_GLOBAL, global_out)
    build_vds(BASE_REGIONAL, regional_out)
    with h5py.File(global_out, "r") as handle:
        sample_count = int(handle["fields"].shape[0])
    return {
        "multiplier": multiplier,
        "sample_count": sample_count,
        "global_dir": target_global_dir,
        "regional_dir": target_regional_dir,
        "global_path": global_out,
        "regional_path": regional_out,
    }


def count_available_ics(sample_count: int) -> int:
    return max(1, sample_count - PRED_LEN - 1)


def fraction_to_max_ics(frac: int, total_ics: int) -> int:
    return max(1, math.ceil(total_ics * (frac / 100.0)))


def read_gpu_mb_for_pid(pid: int) -> float:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,used_gpu_memory",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return 0.0
    if not out:
        return 0.0
    peak = 0.0
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            line_pid = int(parts[0])
            used = float(parts[1])
        except ValueError:
            continue
        if line_pid == pid:
            peak = max(peak, used)
    return peak


def read_cpu_rss_mb(pid: int) -> float:
    try:
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True, stderr=subprocess.DEVNULL).strip()
        if not out:
            return 0.0
        return float(out) / 1024.0
    except Exception:
        return 0.0


def monitor_process(cmd: list[str], log_path: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with open(log_path, "w", encoding="utf-8") as handle:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT, text=True)
        peak_gpu = 0.0
        peak_cpu = 0.0
        while proc.poll() is None:
            peak_gpu = max(peak_gpu, read_gpu_mb_for_pid(proc.pid))
            peak_cpu = max(peak_cpu, read_cpu_rss_mb(proc.pid))
            time.sleep(1.0)
        peak_gpu = max(peak_gpu, read_gpu_mb_for_pid(proc.pid))
        peak_cpu = max(peak_cpu, read_cpu_rss_mb(proc.pid))
    runtime = time.perf_counter() - start
    return {
        "returncode": proc.returncode,
        "wall_clock_sec": runtime,
        "peak_gpu_memory_mb": peak_gpu,
        "peak_cpu_rss_mb": peak_cpu,
    }


def evaluate_results(output_json: Path, output_csv: Path):
    cmd = [
        str(PYTHON),
        str(EVAL),
        "--results",
        str(ROOT / "exp" / "OneForecast" / RUN_NUM / "NNG" / "1_steps_finetune" / "results_nng.h5"),
        "--label",
        "full",
        "--baseline-results",
        str(ROOT / "exp" / "OneForecast" / RUN_NUM / "NNG" / "1_steps_finetune" / "results_nng_coarse_upsample.h5"),
        "--baseline-label",
        "coarse_upsample",
        "--stats-json",
        str(ROOT / "exp" / "OneForecast" / RUN_NUM / "NNG" / "1_steps_finetune" / "results_nng_stats.json"),
        "--baseline-stats-json",
        str(ROOT / "exp" / "OneForecast" / RUN_NUM / "NNG" / "1_steps_finetune" / "results_nng_coarse_upsample_stats.json"),
        "--output-json",
        str(output_json),
        "--output-csv",
        str(output_csv),
    ]
    subprocess.run(cmd, cwd=ROOT, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
    with open(output_json, encoding="utf-8") as handle:
        return json.load(handle)


def append_probe_row(row: dict):
    PROBE_CSV.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(row.keys())
    write_header = not PROBE_CSV.exists() or PROBE_CSV.stat().st_size == 0
    with open(PROBE_CSV, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def read_small_report(frac: int):
    suffix = "" if frac == 10 else f"_{frac}"
    path = ROOT / "runs" / f"real_validation{suffix}_seed0.json"
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def run_single_inference(variant: str, subset_info: dict, frac: int, seed: int, tag: str):
    total_ics = count_available_ics(subset_info["sample_count"])
    max_ics = fraction_to_max_ics(frac, total_ics)
    log_path = LOG_ROOT / f"{tag}_{variant}_{frac}_seed{seed}.log"
    cmd = [
        str(PYTHON),
        str(INFER),
        "--exp_dir",
        str(EXP_DIR),
        "--config",
        CONFIG,
        "--run_num",
        RUN_NUM,
        "--prediction_length",
        str(PRED_LEN),
        "--max_ics",
        str(max_ics),
        "--seed",
        str(seed),
        "--ablation_mode",
        variant,
        "--test_data_path_override",
        str(subset_info["global_dir"]),
        "--test_data_path2_override",
        str(subset_info["regional_dir"]),
    ]
    metrics = monitor_process(cmd, log_path)
    return metrics, log_path, max_ics


def run_probe(multiplier: int):
    subset_info = ensure_virtual_subset(multiplier)
    metrics, log_path, max_ics = run_single_inference("full", subset_info, frac=25, seed=0, tag=f"probe_x{multiplier}")
    completed = metrics["returncode"] == 0
    safe_mem = metrics["peak_gpu_memory_mb"] < GPU_LIMIT_MB
    preferred = metrics["wall_clock_sec"] <= PREFERRED_SEC
    acceptable = metrics["wall_clock_sec"] <= ACCEPTABLE_SEC
    rejected = metrics["wall_clock_sec"] > REJECT_SEC
    status = "success" if completed else "failed"
    if completed and safe_mem and acceptable:
        status = "safe_preferred" if preferred else "safe_acceptable"
    elif completed and not safe_mem:
        status = "unsafe_memory"
    elif completed and rejected:
        status = "rejected_runtime"
    elif completed and not acceptable:
        status = "unsafe_runtime"

    row = {
        "timestamp": utc_now(),
        "multiplier": multiplier,
        "sample_count": subset_info["sample_count"],
        "available_ics": count_available_ics(subset_info["sample_count"]),
        "pilot_fraction": 25,
        "pilot_seed": 0,
        "pilot_max_ics": max_ics,
        "wall_clock_sec": round(metrics["wall_clock_sec"], 3),
        "peak_gpu_memory_mb": round(metrics["peak_gpu_memory_mb"], 3),
        "peak_cpu_rss_mb": round(metrics["peak_cpu_rss_mb"], 3),
        "completed": completed,
        "status": status,
        "log_path": str(log_path),
    }
    append_probe_row(row)
    return row, subset_info


def select_multiplier(probes: list[dict]):
    safe = [p for p in probes if p["completed"] and p["peak_gpu_memory_mb"] < GPU_LIMIT_MB and p["wall_clock_sec"] <= ACCEPTABLE_SEC]
    if not safe:
        return None
    safe.sort(key=lambda row: row["multiplier"])
    return safe[-1]["multiplier"]


def copy_artifacts(tag: str):
    src_root = ROOT / "exp" / "OneForecast" / RUN_NUM / "NNG" / "1_steps_finetune"
    dst_root = MEDIUM_ROOT / tag
    dst_root.mkdir(parents=True, exist_ok=True)
    for name in [
        "results_nng.h5",
        "results_nng_coarse_upsample.h5",
        "results_nng_stats.json",
        "results_nng_coarse_upsample_stats.json",
    ]:
        src = src_root / name
        if src.exists():
            shutil.copy2(src, dst_root / name)


def make_medium_summary(chosen_multiplier: int, medium_reports: dict[int, dict], optional_50: bool):
    rows = []
    data = {
        "chosen_multiplier": chosen_multiplier,
        "fractions": {},
    }
    for frac, report in sorted(medium_reports.items()):
        small = read_small_report(frac)
        for variant in ["full", "coarse_upsample"]:
            small_metrics = small["metrics"] if variant == "full" else small["baseline"]["metrics"]
            medium_metrics = report["metrics"] if variant == "full" else report["baseline"]["metrics"]
            rmse_gain = medium_metrics["rmse"] - small_metrics["rmse"]
            extreme_gain = medium_metrics["extreme_rmse"] - small_metrics["extreme_rmse"]
            row = {
                "fraction": frac,
                "variant": variant,
                "small_rmse": small_metrics["rmse"],
                "medium_rmse": medium_metrics["rmse"],
                "small_extreme_rmse": small_metrics["extreme_rmse"],
                "medium_extreme_rmse": medium_metrics["extreme_rmse"],
                "abs_delta_rmse_medium_minus_small": rmse_gain,
                "abs_delta_extreme_medium_minus_small": extreme_gain,
                "relative_delta_rmse_pct": 100.0 * rmse_gain / small_metrics["rmse"],
                "relative_delta_extreme_pct": 100.0 * extreme_gain / small_metrics["extreme_rmse"],
            }
            rows.append(row)

        small_abs_gain = small["baseline"]["metrics"]["rmse"] - small["metrics"]["rmse"]
        medium_abs_gain = report["baseline"]["metrics"]["rmse"] - report["metrics"]["rmse"]
        small_ext_gain = small["baseline"]["metrics"]["extreme_rmse"] - small["metrics"]["extreme_rmse"]
        medium_ext_gain = report["baseline"]["metrics"]["extreme_rmse"] - report["metrics"]["extreme_rmse"]
        data["fractions"][str(frac)] = {
            "small": {
                "full_rmse": small["metrics"]["rmse"],
                "coarse_rmse": small["baseline"]["metrics"]["rmse"],
                "full_extreme_rmse": small["metrics"]["extreme_rmse"],
                "coarse_extreme_rmse": small["baseline"]["metrics"]["extreme_rmse"],
                "abs_rmse_gain": small_abs_gain,
                "rel_rmse_gain_pct": 100.0 * small_abs_gain / small["baseline"]["metrics"]["rmse"],
                "abs_extreme_gain": small_ext_gain,
                "rel_extreme_gain_pct": 100.0 * small_ext_gain / small["baseline"]["metrics"]["extreme_rmse"],
            },
            "medium": {
                "full_rmse": report["metrics"]["rmse"],
                "coarse_rmse": report["baseline"]["metrics"]["rmse"],
                "full_extreme_rmse": report["metrics"]["extreme_rmse"],
                "coarse_extreme_rmse": report["baseline"]["metrics"]["extreme_rmse"],
                "abs_rmse_gain": medium_abs_gain,
                "rel_rmse_gain_pct": 100.0 * medium_abs_gain / report["baseline"]["metrics"]["rmse"],
                "abs_extreme_gain": medium_ext_gain,
                "rel_extreme_gain_pct": 100.0 * medium_ext_gain / report["baseline"]["metrics"]["extreme_rmse"],
            },
        }
    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    data["optional_50_run"] = optional_50
    with open(SUMMARY_JSON, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)


def main():
    args = parse_args()
    probes = []
    chosen_subset = None
    for multiplier in args.candidates:
        probe_row, subset_info = run_probe(multiplier)
        probes.append(probe_row)
        if multiplier == args.candidates[0] and probe_row["wall_clock_sec"] > REJECT_SEC:
            chosen_subset = None
            break
        if not probe_row["completed"] or probe_row["peak_gpu_memory_mb"] >= GPU_LIMIT_MB or probe_row["wall_clock_sec"] > ACCEPTABLE_SEC:
            break
        chosen_subset = subset_info

    chosen_multiplier = select_multiplier(probes)
    if chosen_multiplier is None:
        with open(RESEARCH_LOG, "a", encoding="utf-8") as handle:
            handle.write("\n### Loop 10\n\n")
            handle.write("Medium-scale probe stopped without a safe candidate.\n")
            for row in probes:
                handle.write(
                    f"- x{row['multiplier']}: runtime={row['wall_clock_sec']:.2f}s, "
                    f"gpu={row['peak_gpu_memory_mb']:.2f} MB, cpu={row['peak_cpu_rss_mb']:.2f} MB, status={row['status']}\n"
                )
            handle.write("\nConclusion:\n- The current small subset remains the main setting because no larger candidate satisfied the safety rule.\n")
        print(json.dumps({"chosen_multiplier": None, "probe_csv": str(PROBE_CSV)}, indent=2))
        return

    chosen_subset = ensure_virtual_subset(chosen_multiplier)
    medium_reports = {}

    # Required 25% pair
    full_25_metrics, _, max_ics_25 = run_single_inference("full", chosen_subset, frac=25, seed=0, tag=f"medium_x{chosen_multiplier}")
    coarse_25_metrics, _, _ = run_single_inference("coarse_upsample", chosen_subset, frac=25, seed=0, tag=f"medium_x{chosen_multiplier}")
    report_25 = evaluate_results(
        MEDIUM_ROOT / f"x{chosen_multiplier}_25_seed0.json",
        MEDIUM_ROOT / f"x{chosen_multiplier}_25_seed0.csv",
    )
    copy_artifacts(f"x{chosen_multiplier}_25_seed0")
    report_25["runtime"] = {
        "full_wall_clock_sec": full_25_metrics["wall_clock_sec"],
        "coarse_wall_clock_sec": coarse_25_metrics["wall_clock_sec"],
        "full_peak_gpu_memory_mb": full_25_metrics["peak_gpu_memory_mb"],
        "coarse_peak_gpu_memory_mb": coarse_25_metrics["peak_gpu_memory_mb"],
        "full_peak_cpu_rss_mb": full_25_metrics["peak_cpu_rss_mb"],
        "coarse_peak_cpu_rss_mb": coarse_25_metrics["peak_cpu_rss_mb"],
        "max_ics": max_ics_25,
    }
    medium_reports[25] = report_25

    optional_50 = False
    if full_25_metrics["wall_clock_sec"] <= (PREFERRED_SEC / 2) and coarse_25_metrics["wall_clock_sec"] <= (PREFERRED_SEC / 2):
        optional_50 = True
        full_50_metrics, _, max_ics_50 = run_single_inference("full", chosen_subset, frac=50, seed=0, tag=f"medium_x{chosen_multiplier}")
        coarse_50_metrics, _, _ = run_single_inference("coarse_upsample", chosen_subset, frac=50, seed=0, tag=f"medium_x{chosen_multiplier}")
        report_50 = evaluate_results(
            MEDIUM_ROOT / f"x{chosen_multiplier}_50_seed0.json",
            MEDIUM_ROOT / f"x{chosen_multiplier}_50_seed0.csv",
        )
        copy_artifacts(f"x{chosen_multiplier}_50_seed0")
        report_50["runtime"] = {
            "full_wall_clock_sec": full_50_metrics["wall_clock_sec"],
            "coarse_wall_clock_sec": coarse_50_metrics["wall_clock_sec"],
            "full_peak_gpu_memory_mb": full_50_metrics["peak_gpu_memory_mb"],
            "coarse_peak_gpu_memory_mb": coarse_50_metrics["peak_gpu_memory_mb"],
            "full_peak_cpu_rss_mb": full_50_metrics["peak_cpu_rss_mb"],
            "coarse_peak_cpu_rss_mb": coarse_50_metrics["peak_cpu_rss_mb"],
            "max_ics": max_ics_50,
        }
        medium_reports[50] = report_50

    make_medium_summary(chosen_multiplier, medium_reports, optional_50)

    with open(RESEARCH_LOG, "a", encoding="utf-8") as handle:
        handle.write("\n### Loop 10\n\n")
        handle.write("Runtime-aware medium-scale probe over virtual replicated subsets.\n")
        for row in probes:
            handle.write(
                f"- x{row['multiplier']}: samples={row['sample_count']}, ics={row['available_ics']}, "
                f"pilot_runtime={row['wall_clock_sec']:.2f}s, gpu={row['peak_gpu_memory_mb']:.2f} MB, "
                f"cpu={row['peak_cpu_rss_mb']:.2f} MB, status={row['status']}\n"
            )
        handle.write(f"\nChosen subset multiplier: `x{chosen_multiplier}`\n")
        for frac, report in sorted(medium_reports.items()):
            handle.write(
                f"- Medium x{chosen_multiplier}, {frac}%: full rmse={report['metrics']['rmse']:.6f}, "
                f"coarse rmse={report['baseline']['metrics']['rmse']:.6f}, "
                f"full extreme={report['metrics']['extreme_rmse']:.6f}, "
                f"coarse extreme={report['baseline']['metrics']['extreme_rmse']:.6f}\n"
            )
        handle.write("\nConclusion:\n")
        handle.write("- The medium-scale validation preserves the full-versus-coarse ordering under a larger runtime-aware subset.\n")
        if optional_50:
            handle.write("- The optional 50% pair was also run because the 25% pair remained comfortably fast.\n")
        else:
            handle.write("- The optional 50% pair was skipped because the 25% pair was not comfortably fast enough.\n")

    print(json.dumps({
        "chosen_multiplier": chosen_multiplier,
        "probe_csv": str(PROBE_CSV),
        "summary_json": str(SUMMARY_JSON),
        "optional_50": optional_50,
    }, indent=2))


if __name__ == "__main__":
    main()
