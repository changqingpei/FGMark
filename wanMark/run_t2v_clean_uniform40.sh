#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/root/autodl-tmp/Wan2.2"
PYTHON_BIN="/root/miniconda3/envs/wan22/bin/python"
DEFAULT_SOURCE_BASE="${REPO_ROOT}/VBench/vbench2_beta_i2v/data/experiment_data/formal_t2v_80_single880/watermarked_suite/base"
DEFAULT_MODEL_ID="${REPO_ROOT}/Wan2.2-TI2V-5B-Diffusers"

EXPERIMENT_NAME="${1:-clean_t2v_uniform40_q10}"
if [[ $# -gt 0 ]]; then
  shift
fi

SOURCE_BASE="${1:-${DEFAULT_SOURCE_BASE}}"
if [[ $# -gt 0 ]]; then
  shift
fi

OUTPUT_ROOT="${REPO_ROOT}/VBench/vbench2_beta_i2v/data/experiment_data/${EXPERIMENT_NAME}"

if [[ ! "${OMP_NUM_THREADS:-}" =~ ^[1-9][0-9]*$ ]]; then
  export OMP_NUM_THREADS=8
fi
if [[ ! "${MKL_NUM_THREADS:-}" =~ ^[1-9][0-9]*$ ]]; then
  export MKL_NUM_THREADS=8
fi
export TOKENIZERS_PARALLELISM=false

cd "${REPO_ROOT}"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"${PYTHON_BIN}" "${REPO_ROOT}/wanMark/generate_clean_t2v_uniform40.py" \
  --source-base "${SOURCE_BASE}" \
  --output-root "${OUTPUT_ROOT}" \
  --num-samples 40 \
  --model-id "${DEFAULT_MODEL_ID}" \
  --width 1280 \
  --height 704 \
  --num-frames 61 \
  --num-inference-steps 50 \
  --video-fps 16 \
  --device cuda:0 \
  --seed-mode random \
  "$@"
