#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <experiment_name> [i2v_model_id] [single_880|group12x4]" >&2
  exit 1
fi

REPO_ROOT="/root/autodl-tmp/Wan2.2"
PYTHON_BIN="/root/miniconda3/envs/wan22/bin/python"
DEFAULT_MODEL_ID="${REPO_ROOT}/Wan2.2-TI2V-5B-Diffusers"

EXPERIMENT_NAME="$1"
MODEL_ID="${2:-${DEFAULT_MODEL_ID}}"
WATERMARK_MODE="${3:-single_880}"

cd "${REPO_ROOT}"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TOKENIZERS_PARALLELISM=false \
"${PYTHON_BIN}" "${REPO_ROOT}/wanMark/formal_eval_runner.py" \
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
  --device cuda:0 \
  --fg-device cuda:0 \
  --spatial-attacks no_attack crf30 crf35 gaussian_std5 gaussian_sigma1 \
  --temporal-attacks full_frame_shuffle insert_count40 delete_count28 frame_average2 \
  --reduced-attack-sample-attacks gaussian_std5 gaussian_sigma1 frame_average2 \
  --reduced-attack-sample-count 40 \
  --cleanup-attack-videos \
  --skip-vbench
