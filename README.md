# DL Project

Project Name: Implementation of Masked Autoencoders Are Scalable Vision Learners

## Team Members

- Aryan Kumar (23/CS/085)
- Chitraksh Kain (23/CS/112)
- Dhruv (23/CS/135)

## Overview

This repository contains our deep learning project work and the implementation of
the paper **Masked Autoencoders Are Scalable Vision Learners**.

The project includes:

- the original MAE codebase adapted for this workspace,
- reproduction scripts for pre-training, fine-tuning, linear probing, and evaluation,
- notes and utilities for running experiments on ImageNet-style data,
- the paper PDF used as the implementation reference.

## Repository Layout

- `mae/` - MAE implementation and reproduction workflow
- `2111.06377v3.pdf` - paper PDF for reference
- `README.md` - project summary and team details

## How to Use

1. Open the `mae/` folder to access the implementation.
2. Review `mae/repro/README.md` for the experiment workflow.
3. Install the Python dependencies from `mae/repro/requirements.txt`.
4. Prepare the ImageNet directory with `train/` and `val/` splits.
5. Run the provided scripts for pre-training, fine-tuning, or evaluation.

## Notes

- The MAE code has been prepared for a modern Python environment.
- Some compatibility adjustments were added so the original code can run with newer PyTorch/timm versions.
- For the exact paper reproduction recipe, use the scripts in `mae/repro/scripts/`.
