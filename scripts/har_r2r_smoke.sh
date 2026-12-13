#!/usr/bin/env bash
set -euo pipefail

# Run from /dqm/R2R/R2R.  Change DATA_DIR if DualCD is stored elsewhere.
DATA_DIR="${DATA_DIR:-/dqm/DualCD/data/HAR}"

CUDA_VISIBLE_DEVICES=1 python -u main_r2r_har_dil.py \
  --data_dir "$DATA_DIR" \
  --source_dir . \
  --checkpoint ./pretrained_model_ckpt/unishape_checkpoint_finetune.pth \
  --cuda cuda:0 \
  --max_domains 2 \
  --epochs 2 \
  --patience 2 \
  --batch_size 16 \
  --max_train_samples 256 \
  --max_val_samples 128 \
  --max_test_samples 128 \
  --output_dir ./result/har_r2r_smoke
