#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
OUTPUT_ROOT="${REPO_ROOT}/outputs/public_temporal_reproduction"
DEVICE="cuda:0"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  cat <<'EOF'
Usage: scripts/run_public_temporal_10.sh [output_root] [device] [evaluator options...]

Regenerates and evaluates the five I2V and five T2V public temporal samples.
Defaults: outputs/public_temporal_reproduction cuda:0
EOF
  exit 0
fi

if [[ $# -ge 1 && "${1}" != -* ]]; then
  OUTPUT_ROOT="${1}"
  shift
fi
if [[ $# -ge 1 && "${1}" != -* ]]; then
  DEVICE="${1}"
  shift
fi

cd "${REPO_ROOT}"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
TOKENIZERS_PARALLELISM=false \
"${PYTHON_BIN}" wanMark/experiments/public_temporal_examples_retest.py \
  --fixture-root "${REPO_ROOT}/examples/public_temporal" \
  --output-root "${OUTPUT_ROOT}" \
  --device "${DEVICE}" \
  "$@"
