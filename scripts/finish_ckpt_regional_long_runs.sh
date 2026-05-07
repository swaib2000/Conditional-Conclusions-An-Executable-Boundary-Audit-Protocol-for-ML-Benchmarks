#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-${PYTHON:-python3}}"
LOG_DIR="runs/logs/regional_official_full_run"
mkdir -p "${LOG_DIR}" runs

EXPECTED_ICS=1420
FULL_RESULTS="exp/OneForecast/20241008-171138/official_regional_full_run_ckpt/NNG/1_steps_finetune/results_nng.h5"
FULL_STATS="exp/OneForecast/20241008-171138/official_regional_full_run_ckpt/NNG/1_steps_finetune/results_nng_stats.json"
COARSE_RESULTS="exp/OneForecast/20241008-171138/official_regional_coarse_full_run_ckpt/NNG/1_steps_finetune/results_nng_coarse_upsample.h5"
COARSE_STATS="exp/OneForecast/20241008-171138/official_regional_coarse_full_run_ckpt/NNG/1_steps_finetune/results_nng_coarse_upsample_stats.json"
SUMMARY_JSON="runs/official_regional_ckpt_long_run_comparison.json"
SUMMARY_CSV="runs/official_regional_ckpt_long_run_comparison.csv"
ORCH_LOG="${LOG_DIR}/ckpt_long_run_orchestrator.log"

log() {
  echo "[$(date --iso-8601=seconds)] $*" | tee -a "${ORCH_LOG}"
}

result_count() {
  local path="$1"
  "${PYTHON_BIN}" - "$path" <<'PY'
import sys
from pathlib import Path
import h5py

path = Path(sys.argv[1])
if not path.exists():
    print(0)
else:
    with h5py.File(path, "r") as handle:
        print(handle["ground_truth"].shape[0])
PY
}

is_running() {
  local pattern="$1"
  pgrep -f "$pattern" >/dev/null 2>&1
}

wait_for_completion() {
  local label="$1"
  local pattern="$2"
  local results="$3"
  local count

  while true; do
    count="$(result_count "${results}")"
    if [ "${count}" -ge "${EXPECTED_ICS}" ]; then
      log "${label} output already complete at ${count}/${EXPECTED_ICS} initial conditions."
      return 0
    fi

    if is_running "${pattern}"; then
      log "${label} is running: ${count}/${EXPECTED_ICS} initial conditions saved so far. Sleeping 300s."
      sleep 300
      continue
    fi

    return 1
  done
}

ensure_run_complete() {
  local label="$1"
  local pattern="$2"
  local script_path="$3"
  local results="$4"
  local count

  if wait_for_completion "${label}" "${pattern}" "${results}"; then
    return 0
  fi

  count="$(result_count "${results}")"
  log "${label} not running and incomplete at ${count}/${EXPECTED_ICS}. Launching ${script_path}."
  "${script_path}" >> "${ORCH_LOG}" 2>&1

  count="$(result_count "${results}")"
  if [ "${count}" -lt "${EXPECTED_ICS}" ]; then
    log "${label} failed to complete. Saved ${count}/${EXPECTED_ICS} initial conditions."
    exit 1
  fi

  log "${label} completed at ${count}/${EXPECTED_ICS} initial conditions."
}

append_benchmark_rows() {
  "${PYTHON_BIN}" - <<'PY'
import csv
import json
from pathlib import Path

root = Path(".")
comparison_path = root / "runs" / "official_regional_ckpt_long_run_comparison.json"
benchmark_path = root / "runs" / "full_benchmark_eval.csv"
if not comparison_path.exists():
    raise SystemExit("comparison json missing")

data = json.loads(comparison_path.read_text())
full = data["metrics"]["full"]
coarse = data["metrics"]["coarse_upsample"]
delta = data["comparison"]

rows = []
if benchmark_path.exists():
    with benchmark_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

rows = [
    row for row in rows
    if row.get("run_id") != "official_regional_ckpt_long_run"
]

rows.extend([
    {
        "run_id": "official_regional_ckpt_long_run",
        "scope": "regional_proxy_ckpt",
        "mode": "full",
        "seed": "0",
        "num_initial_conditions": str(full["num_initial_conditions"]),
        "rmse": f"{full['rmse']:.6f}",
        "extreme_event_rmse": f"{full['extreme_event_rmse']:.6f}",
        "avg_step_time_sec": f"{full['avg_step_time_sec']:.6f}",
        "peak_gpu_memory_mb": f"{full['max_memory_mb']:.6f}",
    },
    {
        "run_id": "official_regional_ckpt_long_run",
        "scope": "regional_proxy_ckpt",
        "mode": "coarse_upsample",
        "seed": "0",
        "num_initial_conditions": str(coarse["num_initial_conditions"]),
        "rmse": f"{coarse['rmse']:.6f}",
        "extreme_event_rmse": f"{coarse['extreme_event_rmse']:.6f}",
        "avg_step_time_sec": f"{coarse['avg_step_time_sec']:.6f}",
        "peak_gpu_memory_mb": f"{coarse['max_memory_mb']:.6f}",
    },
    {
        "run_id": "official_regional_ckpt_long_run",
        "scope": "regional_proxy_ckpt",
        "mode": "full_minus_coarse_upsample",
        "seed": "0",
        "num_initial_conditions": str(full["num_initial_conditions"]),
        "rmse": f"{delta['delta_rmse_vs_baseline']:.6f}",
        "extreme_event_rmse": f"{delta['delta_extreme_rmse_vs_baseline']:.6f}",
        "avg_step_time_sec": f"{delta['delta_avg_step_time_sec']:.6f}",
        "peak_gpu_memory_mb": f"{delta['delta_max_memory_mb']:.6f}",
    },
])

fieldnames = sorted({k for row in rows for k in row})
with benchmark_path.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
PY
}

write_notes() {
  "${PYTHON_BIN}" - <<'PY'
import json
from pathlib import Path

comparison = json.loads(Path("runs/official_regional_ckpt_long_run_comparison.json").read_text())
full = comparison["metrics"]["full"]
coarse = comparison["metrics"]["coarse_upsample"]
delta = comparison["comparison"]

section = f"""
## 2026-04-25: Checkpoint-wired full regional long-run comparison

Completed the checkpoint-wired regional proxy long runs over all valid `{full['num_initial_conditions']}` initial conditions.

Scientifically valid setup:
- global checkpoint: `runs/official_global_assets/best_ckpt.tar`
- regional checkpoint: `exp/OneForecast/20241008-171138/NNG/1_steps_finetune/training_checkpoints/best_ckpt.tar`
- global test source: `runs/official_global_assets/2020.h5`
- regional test source: local proxy `data/regional/test/2020.h5`
- implementation path: DGL on `cuda:0`

Direct comparison:
- `full`: RMSE `{full['rmse']:.6f}`, extreme-event RMSE `{full['extreme_event_rmse']:.6f}`, avg step time `{full['avg_step_time_sec']:.6f}s`, peak GPU memory `{full['max_memory_mb']:.2f} MB`
- `coarse_upsample`: RMSE `{coarse['rmse']:.6f}`, extreme-event RMSE `{coarse['extreme_event_rmse']:.6f}`, avg step time `{coarse['avg_step_time_sec']:.6f}s`, peak GPU memory `{coarse['max_memory_mb']:.2f} MB`
- `full - coarse_upsample`: delta RMSE `{delta['delta_rmse_vs_baseline']:.6f}`, delta extreme-event RMSE `{delta['delta_extreme_rmse_vs_baseline']:.6f}`

Interpretation:
- these are the first completed long-run regional proxy comparisons using the intended checkpoints rather than random initialization;
- the result should be treated as a regional proxy result, not as a substitute for the unreleased official regional benchmark assets.
"""

for note_path in [Path("notes/full_benchmark_eval.md"), Path("notes/research_log.md")]:
    text = note_path.read_text(encoding="utf-8")
    if "## 2026-04-25: Checkpoint-wired full regional long-run comparison" not in text:
        note_path.write_text(text.rstrip() + "\n\n" + section.strip() + "\n", encoding="utf-8")
PY
}

build_final_comparison() {
  log "Building direct RMSE / extreme-event RMSE comparison."
  "${PYTHON_BIN}" scripts/evaluate_regional_benchmark.py \
    --results "${FULL_RESULTS}" \
    --label full \
    --baseline-results "${COARSE_RESULTS}" \
    --baseline-label coarse_upsample \
    --stats-json "${FULL_STATS}" \
    --baseline-stats-json "${COARSE_STATS}" \
    --output-json "${SUMMARY_JSON}" \
    --output-csv "${SUMMARY_CSV}" \
    >> "${ORCH_LOG}" 2>&1

  "${PYTHON_BIN}" - <<'PY'
import json
from pathlib import Path

comparison = json.loads(Path("runs/official_regional_ckpt_long_run_comparison.json").read_text())
full = comparison["metrics"]
base = comparison["baseline"]["metrics"]
comp = comparison["comparison"]
full_compute = comparison["compute"]
base_compute = comparison["baseline"]["compute"]

summary = {
    "metrics": {
        "full": {
            "rmse": full["rmse"],
            "extreme_event_rmse": full["extreme_rmse"],
            "avg_step_time_sec": full_compute.get("avg_step_time_sec"),
            "max_memory_mb": full_compute.get("max_memory_mb"),
            "num_initial_conditions": full_compute.get("num_initial_conditions"),
        },
        "coarse_upsample": {
            "rmse": base["rmse"],
            "extreme_event_rmse": base["extreme_rmse"],
            "avg_step_time_sec": base_compute.get("avg_step_time_sec"),
            "max_memory_mb": base_compute.get("max_memory_mb"),
            "num_initial_conditions": base_compute.get("num_initial_conditions"),
        },
    },
    "comparison": {
        "delta_rmse_vs_baseline": comp["delta_rmse_vs_baseline"],
        "delta_extreme_rmse_vs_baseline": comp["delta_extreme_rmse_vs_baseline"],
        "delta_avg_step_time_sec": (
            (full_compute.get("avg_step_time_sec") or 0.0)
            - (base_compute.get("avg_step_time_sec") or 0.0)
        ),
        "delta_max_memory_mb": (
            (full_compute.get("max_memory_mb") or 0.0)
            - (base_compute.get("max_memory_mb") or 0.0)
        ),
    },
}
Path("runs/official_regional_ckpt_long_run_comparison.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True),
    encoding="utf-8",
)
PY

  append_benchmark_rows
  write_notes
  log "Comparison artifacts written to ${SUMMARY_JSON} and ${SUMMARY_CSV}."
}

log "Starting checkpoint-wired long-run finisher."
ensure_run_complete \
  "full" \
  "official_regional_full_run_ckpt" \
  "./scripts/run_official_regional_full_1418.sh" \
  "${FULL_RESULTS}"

ensure_run_complete \
  "coarse_upsample" \
  "official_regional_coarse_full_run_ckpt" \
  "./scripts/run_official_regional_coarse_1418.sh" \
  "${COARSE_RESULTS}"

build_final_comparison
log "Checkpoint-wired long-run finisher completed successfully."
