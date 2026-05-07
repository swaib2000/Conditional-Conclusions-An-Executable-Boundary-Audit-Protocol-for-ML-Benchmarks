#!/usr/bin/env bash
set -euo pipefail

# Minimal benchmark loop:
# 1. Full regional model inference
# 2. Coarse-upsample ablation inference
# 3. Evaluation and full-vs-ablation comparison

EXP_DIR="${1:-./exp}"
CONFIG="${2:-OneForecast}"
RUN_NUM="${3:-20241008-171138}"
PRED_LEN="${4:-30}"
EXTREME_Q="${5:-0.9}"
SMOKE_FLAG="${6:---smoke_mode}"

python3 inference_nng.py \
  --exp_dir "${EXP_DIR}" \
  --config "${CONFIG}" \
  --run_num "${RUN_NUM}" \
  --prediction_length "${PRED_LEN}" \
  --ics_type default \
  --ablation_mode full \
  ${SMOKE_FLAG}

python3 inference_nng.py \
  --exp_dir "${EXP_DIR}" \
  --config "${CONFIG}" \
  --run_num "${RUN_NUM}" \
  --prediction_length "${PRED_LEN}" \
  --ics_type default \
  --ablation_mode coarse_upsample \
  ${SMOKE_FLAG}

python3 scripts/evaluate_regional_benchmark.py \
  --results "${EXP_DIR}/${CONFIG}/${RUN_NUM}/NNG/1_steps_finetune/results_nng.h5" \
  --stats-json "${EXP_DIR}/${CONFIG}/${RUN_NUM}/NNG/1_steps_finetune/results_nng_stats.json" \
  --baseline-results "${EXP_DIR}/${CONFIG}/${RUN_NUM}/NNG/1_steps_finetune/results_nng_coarse_upsample.h5" \
  --baseline-stats-json "${EXP_DIR}/${CONFIG}/${RUN_NUM}/NNG/1_steps_finetune/results_nng_coarse_upsample_stats.json" \
  --label full \
  --baseline-label coarse_upsample \
  --extreme-quantile "${EXTREME_Q}" \
  --extreme-source error \
  --output-json "runs/benchmark_${RUN_NUM}.json" \
  --output-csv "runs/benchmark_${RUN_NUM}.csv" \
  ${SMOKE_FLAG}
