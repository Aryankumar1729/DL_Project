#!/usr/bin/env bash
set -euo pipefail

: "${IMAGENET_DIR:?Set IMAGENET_DIR to ImageNet root containing train/ and val/}"
GPUS="${GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-29501}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/pretrain_vitb_800ep}"

# Effective batch size target is 4096 from paper settings.
PER_GPU_BATCH=64
TARGET_EFFECTIVE_BATCH=4096
ACCUM_ITER=$(( TARGET_EFFECTIVE_BATCH / (PER_GPU_BATCH * GPUS) ))
if [[ "${ACCUM_ITER}" -lt 1 ]]; then
  ACCUM_ITER=1
fi

echo "Using GPUS=${GPUS}, ACCUM_ITER=${ACCUM_ITER}, OUTPUT_DIR=${OUTPUT_DIR}"

torchrun --nproc_per_node="${GPUS}" --master_port="${MASTER_PORT}" main_pretrain.py \
  --batch_size "${PER_GPU_BATCH}" \
  --accum_iter "${ACCUM_ITER}" \
  --model mae_vit_base_patch16 \
  --norm_pix_loss \
  --mask_ratio 0.75 \
  --epochs 800 \
  --warmup_epochs 40 \
  --blr 1.5e-4 \
  --weight_decay 0.05 \
  --data_path "${IMAGENET_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --log_dir "${OUTPUT_DIR}"
