#!/usr/bin/env bash
# 2D MASS mask-guided SSL pretraining on full intraoral images (448x448).
#
# Step 1 (offline SAM-HQ auto-masks):
#   CUDA_VISIBLE_DEVICES=0,1 ./baselines/MASS/scripts/gen_samhq_masks.sh
# Step 2 (2D MASS DDP pretraining):
#   CUDA_VISIBLE_DEVICES=0,1,2,3 ./baselines/MASS/scripts/train_dental.sh
#   CUDA_VISIBLE_DEVICES=0,1 ./baselines/MASS/scripts/train_dental.sh --resume exp/mass_dental_448/checkpoint-latest.pth
#
# Memory notes (RTX 3090 24GB, 448x448, K=13, bf16 AMP, original channels [32,64,128,256,512]):
#   bs=4 (no ckpt): ~9.5 GB/GPU
#   bs=4 (--use_checkpoint): ~4.9 GB/GPU
#   bs=8 (--use_checkpoint): ~9.3 GB/GPU

set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

TORCHRUN="${TORCHRUN:-/home/zychen/miniconda3/envs/intraoral/bin/torchrun}"
if [[ ! -x "$TORCHRUN" ]]; then TORCHRUN="$(command -v torchrun)"; fi

DATA_ROOT="${DATA_ROOT:-$ROOT/.datasets/intraoral}"
if [[ ! -d "$DATA_ROOT" && -d "$ROOT/.datasets/intraoral1" ]]; then DATA_ROOT="$ROOT/.datasets/intraoral1"; fi
SPLIT_JSON="${SPLIT_JSON:-$DATA_ROOT/train_test_seed0_test0p2_own_aidc_metadent.json}"
MASK_DIR="${MASK_DIR:-$HERE/data_cache/samhq_masks_own_aidc_metadent}"
OUTPUT_DIR="${OUTPUT_DIR:-$HERE/exp/mass_dental_448_own_aidc_metadent}"

if [ -z "${CUDA_VISIBLE_DEVICES:-}" ] && [ -n "${GPUS:-}" ]; then
  CUDA_VISIBLE_DEVICES="$(printf '%s' "$GPUS" | tr ' ' ',')"
fi
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2,3,4,5,6,7}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
read -ra DEVICES <<< "$(printf '%s' "$CUDA_VISIBLE_DEVICES" | tr ',;' '  ')"
if [ "${#DEVICES[@]}" -eq 0 ]; then
  echo "[train_dental] ERROR: CUDA_VISIBLE_DEVICES is empty" >&2
  exit 1
fi

EPOCHS="${EPOCHS:-100}"
BATCH_SIZE="${BATCH_SIZE:-4}"
SAVE_EPOCHS="${SAVE_EPOCHS:-20}"
INPUT_SIZE="${INPUT_SIZE:-448}"
CHANNELS="${CHANNELS:-32,64,128,256,512}"

cd "$HERE"
echo "[train_dental] GPUS=${CUDA_VISIBLE_DEVICES} NUM_GPUS=${#DEVICES[@]} bs/gpu=${BATCH_SIZE} epochs=${EPOCHS} input=${INPUT_SIZE} mask_dir=${MASK_DIR}"
"$TORCHRUN" --nproc_per_node="${#DEVICES[@]}" --master_port="${MASTER_PORT:-29521}" dental_train.py \
  --mask_dir "$MASK_DIR" \
  --split_json "$SPLIT_JSON" \
  --input_size "$INPUT_SIZE" \
  --channels "$CHANNELS" \
  --batch_size "$BATCH_SIZE" \
  --epochs "$EPOCHS" \
  --save_epochs "$SAVE_EPOCHS" \
  --output_dir "$OUTPUT_DIR" \
  "$@"
