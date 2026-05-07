#!/usr/bin/env python3
"""Build a runtime / cost comparison table from completed regional proxy long runs."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
COMPARISON_JSON = ROOT / "runs" / "official_regional_ckpt_long_run_comparison.json"
LOG_DIR = ROOT / "runs" / "logs" / "regional_official_full_run"
OUT_CSV = ROOT / "runs" / "runtime_cost_comparison.csv"
OUT_JSON = ROOT / "runs" / "runtime_cost_comparison.json"


TIME_FILES = {
    "full": LOG_DIR / "full_1418_ckpt.time",
    "coarse_upsample": LOG_DIR / "coarse_1418_ckpt.time",
}


def load_comparison() -> dict:
    return json.loads(COMPARISON_JSON.read_text(encoding="utf-8"))


def load_wall_clock(path: Path) -> float:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("wall_clock_seconds="):
            return float(line.split("=", 1)[1])
    raise ValueError(f"wall_clock_seconds missing from {path}")


def build_table(payload: dict) -> list[dict[str, object]]:
    table = []
    for mode in ["full", "coarse_upsample"]:
        row = payload["metrics"][mode]
        wall_clock_sec = load_wall_clock(TIME_FILES[mode])
        table.append(
            {
                "mode": mode,
                "source_label": "official_regional_ckpt_long_run",
                "num_initial_conditions": int(row["num_initial_conditions"]),
                "avg_step_time_sec": float(row["avg_step_time_sec"]),
                "wall_clock_sec": wall_clock_sec,
                "wall_clock_hours": wall_clock_sec / 3600.0,
                "peak_gpu_memory_mb": float(row["max_memory_mb"]),
                "status": "completed_official_dgl_proxy_long_run",
                "notes": (
                    "Derived from completed checkpoint-wired official-DGL regional proxy long runs; "
                    "used for runtime/cost comparison, not benchmark accuracy claims."
                ),
            }
        )
    return table


def write_csv(table: list[dict[str, object]]) -> None:
    fieldnames = [
        "mode",
        "source_label",
        "num_initial_conditions",
        "avg_step_time_sec",
        "wall_clock_sec",
        "wall_clock_hours",
        "peak_gpu_memory_mb",
        "status",
        "notes",
    ]
    with OUT_CSV.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(table)


def write_json(table: list[dict[str, object]]) -> None:
    payload = {
        "source": str(COMPARISON_JSON.relative_to(ROOT)),
        "rows": table,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2))


def main() -> None:
    payload = load_comparison()
    table = build_table(payload)
    write_csv(table)
    write_json(table)


if __name__ == "__main__":
    main()
