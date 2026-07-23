#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
GENERIC_SCRIPT="${REPO_ROOT}/scripts/run_t2v_single880.sh"
DEFAULT_MODEL_ID="${REPO_ROOT}/Wan2.2-TI2V-5B-Diffusers"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <experiment_name> [t2v_model_id] [seed] [generation_seed]" >&2
  exit 1
fi

EXPERIMENT_NAME="$1"
MODEL_ID="${2:-${DEFAULT_MODEL_ID}}"
SEED="${3:-20260518}"
GENERATION_SEED="${4:-}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

bash "${GENERIC_SCRIPT}" "${EXPERIMENT_NAME}" "${MODEL_ID}" group12x4 "${SEED}" "${GENERATION_SEED}"
