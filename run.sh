#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

DATA_ROOT="${DATA_ROOT:-../furid-data-gen/output/chunked_renders}"
CONFIG_PATH="${CONFIG_PATH:-configs/train.yaml}"
BACKBONE_ARG="${1:-efficientnet_b1}"
PLUS_WEIGHT="${PLUS_WEIGHT:-0.9}"

run_one() {
  local backbone="$1"
  local out_dir="$2"
  uv run furid-train --config "${CONFIG_PATH}" \
    --backbone "${backbone}" \
    --data-root "${DATA_ROOT}" \
    --plus-weight "${PLUS_WEIGHT}" \
    --output-dir "${out_dir}"
}

case "${BACKBONE_ARG}" in
  efficientnet_b0)
    run_one "efficientnet_b0" "runs/effb0"
    ;;
  efficientnet_b1)
    run_one "efficientnet_b1" "runs/effb1"
    ;;
  efficientnet_b2)
    run_one "efficientnet_b2" "runs/effb2"
    ;;
  edgeface_xs_gamma_06)
    run_one "edgeface_xs_gamma_06" "runs/edgeface_xs_g06"
    ;;
  all)
    run_one "efficientnet_b0" "runs/effb0"
    run_one "efficientnet_b1" "runs/effb1"
    run_one "efficientnet_b2" "runs/effb2"
    run_one "edgeface_xs_gamma_06" "runs/edgeface_xs_g06"
    ;;
  *)
    echo "Unsupported backbone: ${BACKBONE_ARG}" >&2
    echo "Usage: ./run.sh [efficientnet_b0|efficientnet_b1|efficientnet_b2|edgeface_xs_gamma_06|all]" >&2
    exit 1
    ;;
esac
