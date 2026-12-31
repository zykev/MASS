#!/usr/bin/env bash
# Offline SAM-HQ 2D auto-mask generation for MASS dental pretraining (full images).
#
# Usage:
#   CUDA_VISIBLE_DEVICES=0,1 ./baselines/MASS/scripts/gen_samhq_masks.sh
#   CUDA_VISIBLE_DEVICES=1 ./baselines/MASS/scripts/gen_samhq_masks.sh --max_images 20
#
# Override via env vars:
#   PYTHON / DATA_ROOT / SPLIT_JSON / OUTPUT_DIR / SAM_MODEL_TYPE / SAM_CHECKPOINT

set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

PYTHON="${PYTHON:-/home/zychen/miniconda3/envs/intraoral/bin/python}"
if [[ ! -x "$PYTHON" ]]; then PYTHON="$(command -v python3)"; fi

DATA_ROOT="${DATA_ROOT:-$ROOT/.datasets/intraoral}"
if [[ ! -d "$DATA_ROOT" && -d "$ROOT/.datasets/intraoral1" ]]; then DATA_ROOT="$ROOT/.datasets/intraoral1"; fi
SPLIT_JSON="${SPLIT_JSON:-$DATA_ROOT/train_test_seed0_test0p2_own_aidc_metadent.json}"
OUTPUT_DIR="${OUTPUT_DIR:-$HERE/data_cache/samhq_masks_own_aidc_metadent}"

EXTRA_ARGS=()
if [[ -n "${SAM_MODEL_TYPE:-}" ]]; then EXTRA_ARGS+=(--sam_model_type "$SAM_MODEL_TYPE"); fi
if [[ -n "${SAM_CHECKPOINT:-}" ]]; then EXTRA_ARGS+=(--sam_checkpoint "$SAM_CHECKPOINT"); fi

echo "[gen_samhq_masks] PYTHON=$PYTHON CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all} OUTPUT_DIR=$OUTPUT_DIR"
"$PYTHON" "$HERE/preprocessing_2d/generate_samhq_masks.py" \
  --data_root "$DATA_ROOT" \
  --split_json "$SPLIT_JSON" \
  --partition train \
  --output_dir "$OUTPUT_DIR" \
  "${EXTRA_ARGS[@]}" \
  "$@"
