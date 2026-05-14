#!/usr/bin/env bash
set -euo pipefail

: "${IMAGENET_DIR:?Set IMAGENET_DIR to ImageNet root containing train/ and val/}"
: "${PRETRAIN_CKPT:?Set PRETRAIN_CKPT to MAE pretrain checkpoint path}"

GPUS="${GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-29502}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/finetune_vitb_100ep}"

# Effective batch size target is 1024 from paper settings.
PER_GPU_BATCH=32
TARGET_EFFECTIVE_BATCH=1024
ACCUM_ITER=$(( TARGET_EFFECTIVE_BATCH / (PER_GPU_BATCH * GPUS) ))
if [[ "${ACCUM_ITER}" -lt 1 ]]; then
  ACCUM_ITER=1
fi

echo "Using GPUS=${GPUS}, ACCUM_ITER=${ACCUM_ITER}, OUTPUT_DIR=${OUTPUT_DIR}"

torchrun --nproc_per_node="${GPUS}" --master_port="${MASTER_PORT}" main_finetune.py \
  --batch_size "${PER_GPU_BATCH}" \
  --accum_iter "${ACCUM_ITER}" \
  --model vit_base_patch16 \
  --finetune "${PRETRAIN_CKPT}" \
  --epochs 100 \
  --blr 5e-4 \
  --layer_decay 0.65 \
  --weight_decay 0.05 \
  --drop_path 0.1 \
  --mixup 0.8 \
  --cutmix 1.0 \
  --reprob 0.25 \
  --dist_eval \
  --data_path "${IMAGENET_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --log_dir "${OUTPUT_DIR}"
