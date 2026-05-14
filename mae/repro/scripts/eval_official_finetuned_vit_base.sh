#!/usr/bin/env bash
set -euo pipefail

: "${IMAGENET_DIR:?Set IMAGENET_DIR to ImageNet root containing train/ and val/}"
: "${FINETUNED_CKPT:?Set FINETUNED_CKPT to mae_finetuned_vit_base.pth path}"

GPUS="${GPUS:-1}"
MASTER_PORT="${MASTER_PORT:-29504}"

torchrun --nproc_per_node="${GPUS}" --master_port="${MASTER_PORT}" main_finetune.py \
  --eval \
  --resume "${FINETUNED_CKPT}" \
  --model vit_base_patch16 \
  --batch_size 16 \
  --data_path "${IMAGENET_DIR}"
