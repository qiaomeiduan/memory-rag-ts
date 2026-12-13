#!/bin/bash
set -euo pipefail

# Reproduce the four A->B pairs in the main-paper Table 6.
# Use one seed by default. Override with, for example: SEED=43 EPOCHS=300 bash ...
SEED="${SEED:-42}"
EPOCHS="${EPOCHS:-300}"
ENSEMBLE="${ENSEMBLE:-1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
KB_BATCH_SIZE="${KB_BATCH_SIZE:-8192}"
SAVE_PATH="${SAVE_PATH:-continual_table6.csv}"

run_pair() {
  local dataset_a="$1"
  local dataset_b="$2"
  local method="$3"

  python main_r2r_continual.py \
    --dataset_a "$dataset_a" \
    --dataset_b "$dataset_b" \
    --method "$method" \
    --dataroot ./30NewDatasets \
    --source_dir . \
    --epoch_a "$EPOCHS" \
    --epoch_b "$EPOCHS" \
    --ensemble_num_model "$ENSEMBLE" \
    --batch_size "$BATCH_SIZE" \
    --kb_batch_size "$KB_BATCH_SIZE" \
    --random_seed "$SEED" \
    --cuda cuda:0 \
    --save_path "$SAVE_PATH"
}

for method in parameter r2r; do
  run_pair AsphaltRegularityUni_eq FloodModeling1_disc "$method"
  run_pair GesturePebbleZ1_eq Colposcopy "$method"
  run_pair AllGestureWiimoteX_eq AllGestureWiimoteY_eq "$method"
  run_pair GestureMidAirD1_eq GestureMidAirD2_eq "$method"
done
