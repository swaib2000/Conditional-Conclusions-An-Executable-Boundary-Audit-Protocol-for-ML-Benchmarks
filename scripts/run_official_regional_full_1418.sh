#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT_DIR}"

EXP_ROOT="exp/OneForecast/20241008-171138"
GLOBAL_CKPT="runs/official_global_assets/best_ckpt.tar"
REGIONAL_CKPT="${EXP_ROOT}/NNG/1_steps_finetune/training_checkpoints/best_ckpt.tar"
RUN_DIR="${EXP_ROOT}/official_regional_full_run_ckpt"
LOG_DIR="runs/logs/regional_official_full_run"
mkdir -p "${RUN_DIR}" "${LOG_DIR}"

PYTHON_BIN="${PYTHON_BIN:-${PYTHON:-python3}}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export DGLBACKEND="${DGLBACKEND:-pytorch}"
export DGL_SKIP_GRAPHBOLT="${DGL_SKIP_GRAPHBOLT:-1}"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-8}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True,max_split_size_mb:512}"
export LD_LIBRARY_PATH="${NVIDIA_CUDA_NVRTC_LIB:-}:${NVIDIA_CUDA_RUNTIME_LIB:-}:${LD_LIBRARY_PATH:-}"

LOG_FILE="${LOG_DIR}/full_1418_ckpt.log"
TIME_FILE="${LOG_DIR}/full_1418_ckpt.time"
GPU_MONITOR_FILE="${LOG_DIR}/full_1418_ckpt_gpu.csv"

echo "====" | tee -a "${LOG_FILE}"
echo "Starting full regional run at $(date --iso-8601=seconds)" | tee -a "${LOG_FILE}"
echo "Run directory: ${RUN_DIR}" | tee -a "${LOG_FILE}"
echo "Global checkpoint: ${GLOBAL_CKPT}" | tee -a "${LOG_FILE}"
echo "Regional checkpoint: ${REGIONAL_CKPT}" | tee -a "${LOG_FILE}"
echo "Python: ${PYTHON_BIN}" | tee -a "${LOG_FILE}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" | tee -a "${LOG_FILE}"

"${PYTHON_BIN}" - <<'PY' | tee -a "${LOG_FILE}"
import torch
print("torch.cuda.is_available =", torch.cuda.is_available())
if torch.cuda.is_available():
    print("cuda.device_name =", torch.cuda.get_device_name(0))
PY

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tee -a "${LOG_FILE}"
if [ ! -f "${GPU_MONITOR_FILE}" ]; then
  echo "timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm" > "${GPU_MONITOR_FILE}"
fi
nvidia-smi --query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,power.draw,clocks.sm --format=csv,noheader,nounits -l 5 >> "${GPU_MONITOR_FILE}" &
GPU_MONITOR_PID=$!
cleanup() {
  if kill -0 "${GPU_MONITOR_PID}" >/dev/null 2>&1; then
    kill "${GPU_MONITOR_PID}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

cat <<'EOF' | tee -a "${LOG_FILE}"
Note:
- This script runs all initial conditions under the released regional inference path.
- The published OneForecast/NNG code still enforces batch size = 1.
- As a result, this script uses the official GPU path but cannot guarantee sustained 90%+ GPU utilization or 48 GB occupancy without changing model internals.
EOF

/usr/bin/time -f 'wall_clock_seconds=%e\nmax_cpu_rss_kb=%M' -o "${TIME_FILE}" \
  -a \
  "${PYTHON_BIN}" inference_nng.py \
  --exp_dir ./exp \
  --config OneForecast \
  --run_num 20241008-171138 \
  --prediction_length 41 \
  --finetune_dir official_regional_full_run_ckpt \
  --ablation_mode full \
  --seed 0 \
  --ics_type default \
  --ic_batch_size 1 \
  --resume_inference \
  --checkpoint_path_override "${GLOBAL_CKPT}" \
  --checkpoint_path2_override "${REGIONAL_CKPT}" \
  --test_data_path_override runs/official_global_assets \
  --test_data_path2_override data/regional/test \
  --global_means_path_override runs/official_global_assets/mean.npy \
  --global_stds_path_override runs/official_global_assets/std.npy \
  >> "${LOG_FILE}" 2>&1

echo "Finished full regional run at $(date --iso-8601=seconds)" | tee -a "${LOG_FILE}"
echo "Timing summary:" | tee -a "${LOG_FILE}"
cat "${TIME_FILE}" | tee -a "${LOG_FILE}"
