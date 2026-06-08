#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="/root/autodl-tmp/Wan2.2"
GENERIC_SCRIPT="${REPO_ROOT}/wanMark/run_t2v_formal_eval.sh"
DEFAULT_MODEL_ID="${REPO_ROOT}/Wan2.2-TI2V-5B-Diffusers"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <experiment_name> [t2v_model_id]" >&2
  exit 1
fi

EXPERIMENT_NAME="$1"
MODEL_ID="${2:-${DEFAULT_MODEL_ID}}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

bash "${GENERIC_SCRIPT}" "${EXPERIMENT_NAME}" "${MODEL_ID}" group12x4
