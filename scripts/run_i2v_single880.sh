#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <experiment_name> [i2v_model_id] [single_880|group12x4] [seed] [generation_seed]" >&2
  exit 1
fi

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
DEFAULT_MODEL_ID="${REPO_ROOT}/Wan2.2-TI2V-5B-Diffusers"
DEFAULT_SEED="20260511"

EXPERIMENT_NAME="$1"
MODEL_ID="${2:-${DEFAULT_MODEL_ID}}"
WATERMARK_MODE="${3:-single_880}"
SEED="${4:-${DEFAULT_SEED}}"
GENERATION_SEED="${5:-}"

GENERATION_ARGS=()
if [[ -n "${GENERATION_SEED}" ]]; then
  GENERATION_ARGS+=(--generation-seed "${GENERATION_SEED}")
fi

cd "${REPO_ROOT}"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TOKENIZERS_PARALLELISM=false \
"${PYTHON_BIN}" -m wanMark.evaluation.formal_runner \
  --experiment-name "${EXPERIMENT_NAME}" \
  --output-root "${REPO_ROOT}/VBench/vbench2_beta_i2v/data/experiment_data" \
  --batch-image-dir "${REPO_ROOT}/VBench/vbench2_beta_i2v/data/origin" \
  --task-type i2v \
  --num-samples 80 \
  --sample-selection-mode uniform \
  --selection-pool-limit 200 \
  --model-id "${MODEL_ID}" \
  --watermark-capacity-mode "${WATERMARK_MODE}" \
  --width 1280 \
  --height 704 \
  --num-frames 61 \
  --num-inference-steps 50 \
  --num-inversion-steps 50 \
  --seed "${SEED}" \
  --device cuda:0 \
  --fg-device cuda:0 \
  --spatial-attacks no_attack crf30 crf35 gaussian_std5 gaussian_sigma1 \
  --temporal-attacks full_frame_shuffle insert_count40 delete_count28 frame_average2 \
  --reduced-attack-sample-attacks gaussian_std5 gaussian_sigma1 frame_average2 \
  --reduced-attack-sample-count 40 \
  --cleanup-attack-videos \
  --skip-vbench \
  "${GENERATION_ARGS[@]}"
