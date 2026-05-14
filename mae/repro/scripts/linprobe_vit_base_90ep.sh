#!/usr/bin/env bash
set -euo pipefail

: "${IMAGENET_DIR:?Set IMAGENET_DIR to ImageNet root containing train/ and val/}"
: "${PRETRAIN_CKPT:?Set PRETRAIN_CKPT to MAE pretrain checkpoint path}"

GPUS="${GPUS:-8}"
MASTER_PORT="${MASTER_PORT:-29503}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/linprobe_vitb_90ep}"

# Effective batch size target is 16384 from paper settings.
PER_GPU_BATCH=512
TARGET_EFFECTIVE_BATCH=16384
ACCUM_ITER=$(( TARGET_EFFECTIVE_BATCH / (PER_GPU_BATCH * GPUS) ))
if [[ "${ACCUM_ITER}" -lt 1 ]]; then
  ACCUM_ITER=1
fi

echo "Using GPUS=${GPUS}, ACCUM_ITER=${ACCUM_ITER}, OUTPUT_DIR=${OUTPUT_DIR}"

torchrun --nproc_per_node="${GPUS}" --master_port="${MASTER_PORT}" main_linprobe.py \
  --batch_size "${PER_GPU_BATCH}" \
  --accum_iter "${ACCUM_ITER}" \
  --model vit_base_patch16 \
  --cls_token \
  --finetune "${PRETRAIN_CKPT}" \
  --epochs 90 \
  --blr 0.1 \
  --weight_decay 0.0 \
  --dist_eval \
  --data_path "${IMAGENET_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --log_dir "${OUTPUT_DIR}"
