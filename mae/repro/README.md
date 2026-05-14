# MAE Reproduction Workflow (arXiv:2111.06377v3)

This folder provides the experiment workflow used in our MAE project to reproduce
ImageNet-1K results from "Masked Autoencoders Are Scalable Vision Learners".

## What is included

- Environment requirements for Python + PyTorch training.
- Shell scripts for pre-training, fine-tuning, linear probing, and evaluation.
- A small log parser to summarize final metrics.

## Dataset layout

Set `IMAGENET_DIR` to a directory containing:

- `train/`
- `val/`

Example:

```text
/path/to/imagenet
  train/
  val/
```

## Quick start

1) Create and activate a Python environment.

2) Install dependencies:

```bash
pip install -r repro/requirements.txt
```

Optional: download ViT-Base checkpoints for sanity checks:

```bash
bash repro/scripts/download_official_ckpts.sh
```

3) Run pre-training (single node; uses gradient accumulation to simulate larger effective batch):

```bash
IMAGENET_DIR=/path/to/imagenet GPUS=8 bash repro/scripts/pretrain_vit_base_800ep.sh
```

4) Fine-tune the pre-trained checkpoint:

```bash
IMAGENET_DIR=/path/to/imagenet PRETRAIN_CKPT=outputs/pretrain_vitb_800ep/checkpoint-799.pth GPUS=8 bash repro/scripts/finetune_vit_base_100ep.sh
```

5) Linear probe the pre-trained checkpoint:

```bash
IMAGENET_DIR=/path/to/imagenet PRETRAIN_CKPT=outputs/pretrain_vitb_800ep/checkpoint-799.pth GPUS=8 bash repro/scripts/linprobe_vit_base_90ep.sh
```

6) Parse final metrics:

```bash
python repro/tools/parse_log.py --log outputs/finetune_vitb_100ep/log.txt
python repro/tools/parse_log.py --log outputs/linprobe_vitb_90ep/log.txt
```

7) Evaluate official fine-tuned ViT-Base checkpoint (optional sanity check):

```bash
IMAGENET_DIR=/path/to/imagenet FINETUNED_CKPT=checkpoints/mae_finetuned_vit_base.pth bash repro/scripts/eval_official_finetuned_vit_base.sh
```

## Reference numbers

Reference values reported in the MAE project setup for ViT-Base:

- Fine-tuning (ImageNet-1K): around 83.5-83.7 top-1.
- Linear probing: around 67.8 top-1.

## Notes

- The reference implementation was validated with `timm==0.3.2`. This workspace includes a compatibility warning instead of hard-failing on newer timm versions.
- Exact matching can vary with software stack, CUDA/cuDNN, seeds, and hardware.
