#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-./data/ISRUC-S3}"
SOURCE_DIR="${SOURCE_DIR:-./source_load_all_bal_10}"
GPU="${GPU:-1}"

CUDA_VISIBLE_DEVICES="$GPU" python -u main_r2r_har_dil.py \
  --dataset_name ISRUC-S3 \
  --expected_classes 5 \
  --data_dir "$DATA_DIR" \
  --source_dir "$SOURCE_DIR" \
  --checkpoint ./pretrained_model_ckpt/unishape_checkpoint_finetune.pth \
  --cuda cuda:0 \
  --seed 42 \
  --max_domains 10 \
  --epochs 100 \
  --patience 15 \
  --batch_size 16 \
  --max_train_samples 0 \
  --max_val_samples 0 \
  --max_test_samples 0 \
  --lr 5e-4 \
  --faiss_near_num 20 \
  --shape_ratio 0.6 \
  --shape_alpha 0.05 \
  --rag_nlist 256 \
  --kb_batch_size 2048 \
  --retrieval_audit_samples_per_domain 5 \
  --retrieval_audit_neighbors 20 \
  --output_dir ./result/isruc_r2r_full_seed42
