#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

WATERMARKED_ROOT="${WATERMARKED_ROOT:-/root/autodl-tmp/Wan2.2/VBench/vbench2_beta_i2v/data/experiment_data/formal_i2v_80_group12x4_q10_ffref/watermarked_suite/base}"
CLEAN_ROOT="${CLEAN_ROOT:-/root/autodl-tmp/Wan2.2/VBench/vbench2_beta_i2v/data/experiment_data/clean_i2v_uniform100}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/root/autodl-tmp/Wan2.2/VBench/vbench2_beta_i2v/data/experiment_data/vbench_clean100_vs_wm80_i2v_q10}"
IMAGE_ROOT="${IMAGE_ROOT:-/root/autodl-tmp/Wan2.2/VBench/vbench2_beta_i2v/data/origin}"
VBENCH_REPO="${VBENCH_REPO:-/root/autodl-tmp/Wan2.2/VBench}"
PYTHON_BIN="${PYTHON_BIN:-/root/miniconda3/envs/wan22/bin/python}"
LOCAL_DIMS_FLAG=("--local-dims-only")

if [[ "${INCLUDE_MISSING_LOCAL_DIMS:-0}" == "1" ]]; then
  LOCAL_DIMS_FLAG=()
fi

python3 "$SCRIPT_DIR/prepare_clean_vs_watermarked_i2v_vbench.py" \
  --watermarked-root "$WATERMARKED_ROOT" \
  --clean-root "$CLEAN_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --image-root "$IMAGE_ROOT" \
  --vbench-repo "$VBENCH_REPO" \
  --python-bin "$PYTHON_BIN" \
  "${LOCAL_DIMS_FLAG[@]}" \
  "$@"
