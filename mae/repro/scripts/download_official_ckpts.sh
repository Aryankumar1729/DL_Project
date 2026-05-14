#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${OUT_DIR:-checkpoints}"
mkdir -p "${OUT_DIR}"

curl -L "https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth" -o "${OUT_DIR}/mae_pretrain_vit_base.pth"
curl -L "https://dl.fbaipublicfiles.com/mae/finetune/mae_finetuned_vit_base.pth" -o "${OUT_DIR}/mae_finetuned_vit_base.pth"

echo "Downloaded to ${OUT_DIR}" 
