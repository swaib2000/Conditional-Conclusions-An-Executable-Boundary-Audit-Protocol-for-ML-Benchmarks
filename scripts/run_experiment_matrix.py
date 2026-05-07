#!/usr/bin/env python3
"""Run queued experiments serially, capture logs, and update queue/results."""

import argparse
import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
QUEUE_PATH = ROOT / "runs" / "queue.csv"
RESULTS_PATH = ROOT / "runs" / "results.csv"
LOG_DIR = ROOT / "runs" / "logs"
OUTPUT_DIR = ROOT / "runs" / "outputs"
RESEARCH_LOG = ROOT / "notes" / "research_log.md"
RUN_ONE = ROOT / "scripts" / "run_one_experiment.sh"
PARSE_METRICS = ROOT / "scripts" / "parse_metrics.py"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-jobs", type=int, default=None)
    parser.add_argument("--smoke_mode", action="store_true")
    return parser.parse_args()


def read_csv(path: Path):
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows, fieldnames):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def append_research_log(entry: str):
    with open(RESEARCH_LOG, "a", encoding="utf-8") as handle:
        handle.write(entry)


def load_metrics(metrics_path: Path):
    with open(metrics_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def update_best_summary(results_rows):
    done_rows = [row for row in results_rows if row.get("status") == "done"]
    if done_rows:
        return done_rows[-1].get("best_summary", "Latest completed run available.")
    blocked_rows = [row for row in results_rows if row.get("status") in {"blocked", "failed"}]
    if blocked_rows:
        return blocked_rows[-1].get("best_summary", "Latest run is blocked.")
    return "No experiment has produced a result yet."


def main():
    args = parse_args()
    queue_rows = read_csv(QUEUE_PATH)
    queue_fields = list(queue_rows[0].keys())

    pending = [row for row in queue_rows if row["status"] == "pending"]
    pending.sort(key=lambda row: int(row["priority"]))
    if args.max_jobs is not None:
        pending = pending[: args.max_jobs]

    ran_count = 0
    for job in pending:
        exp_id = job["exp_id"]
        started_at = datetime.utcnow().isoformat(timespec="seconds") + "Z"
        job["status"] = "running"
        job["last_update"] = started_at
        write_csv(QUEUE_PATH, queue_rows, queue_fields)

        log_path = LOG_DIR / f"{exp_id}.log"
        metrics_path = OUTPUT_DIR / f"{exp_id}.json"
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        cmd = [
            str(RUN_ONE),
            exp_id,
            job["variant"],
            job["data_frac"],
            job["seed"],
            job["split_type"],
            job["run_mode"],
        ]
        if args.smoke_mode:
            cmd.append("--smoke_mode")

        with open(log_path, "w", encoding="utf-8") as handle:
            proc = subprocess.run(
                cmd,
                cwd=ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                text=True,
            )

        final_status = "failed" if proc.returncode != 0 else "done"
        blocker = ""
        best_summary = "No result produced."
        if metrics_path.exists():
            metrics = load_metrics(metrics_path)
            metrics["log_path"] = str(log_path)
            with open(metrics_path, "w", encoding="utf-8") as handle:
                json.dump(metrics, handle, indent=2, sort_keys=True)
            blocker = metrics.get("blocker", "")
            best_summary = metrics.get("best_summary", best_summary)
            if metrics.get("status") == "blocked":
                final_status = "failed"

            subprocess.run(
                ["python3", str(PARSE_METRICS), "--metrics-json", str(metrics_path), "--output-csv", str(RESULTS_PATH)],
                cwd=ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
            )

        for row in queue_rows:
            if row["exp_id"] == exp_id:
                row["status"] = final_status
                row["notes"] = best_summary if not blocker else f"{best_summary} Blocker: {blocker}"
                row["last_update"] = datetime.utcnow().isoformat(timespec="seconds") + "Z"
                break
        write_csv(QUEUE_PATH, queue_rows, queue_fields)

        results_rows = read_csv(RESULTS_PATH) if RESULTS_PATH.exists() and RESULTS_PATH.stat().st_size else []
        current_best = update_best_summary(results_rows)
        log_entry = (
            f"\n### Queue Run {exp_id}\n\n"
            f"- Variant: `{job['variant']}`\n"
            f"- Data fraction: `{job['data_frac']}%`\n"
            f"- Seed: `{job['seed']}`\n"
            f"- Queue status: `{final_status}`\n"
            f"- Summary: {best_summary}\n"
            f"- Current best result: {current_best}\n"
        )
        append_research_log(log_entry)
        ran_count += 1

    print(json.dumps({"ran_jobs": ran_count, "queue_path": str(QUEUE_PATH), "results_path": str(RESULTS_PATH)}))


if __name__ == "__main__":
    main()
