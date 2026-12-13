#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-./data/HAR}"
GPU="${GPU:-1}"
OUT_ROOT="${OUT_ROOT:-./result/har_r2r_search}"
LOG_ROOT="${LOG_ROOT:-./logs/har_r2r_search}"
mkdir -p "$OUT_ROOT" "$LOG_ROOT"

# id|learning_rate|batch_size|top_k|shape_ratio|shape_alpha
# A deliberately small, diverse search for one 2080 Ti.  All candidates use the
# same three-domain stream and seed.  Selection uses validation_score, never test_ACC.
CONFIGS=(
  "c01|1e-4|16|10|0.3|0.01"
  "c02|1e-4|32|20|0.6|0.05"
  "c03|3e-4|16|20|0.3|0.05"
  "c04|3e-4|32|10|0.6|0.01"
  "c05|5e-4|16|20|0.6|0.05"
  "c06|5e-4|32|10|0.3|0.01"
  "c07|1e-3|16|10|0.6|0.01"
  "c08|1e-3|32|20|0.3|0.05"
)

for spec in "${CONFIGS[@]}"; do
  IFS='|' read -r id lr batch topk shape_ratio shape_alpha <<< "$spec"
  output_dir="$OUT_ROOT/$id"
  summary="$output_dir/summary.json"
  if [[ -s "$summary" ]]; then
    echo "[$id] completed; skipping"
    continue
  fi

  echo "[$id] lr=$lr batch=$batch topk=$topk shape_ratio=$shape_ratio shape_alpha=$shape_alpha"
  CUDA_VISIBLE_DEVICES="$GPU" python -u main_r2r_har_dil.py \
    --data_dir "$DATA_DIR" \
    --source_dir . \
    --checkpoint ./pretrained_model_ckpt/unishape_checkpoint_finetune.pth \
    --cuda cuda:0 \
    --seed 42 \
    --max_domains 3 \
    --epochs 50 \
    --patience 10 \
    --batch_size "$batch" \
    --max_train_samples 0 \
    --max_val_samples 0 \
    --max_test_samples 0 \
    --lr "$lr" \
    --faiss_near_num "$topk" \
    --shape_ratio "$shape_ratio" \
    --shape_alpha "$shape_alpha" \
    --output_dir "$output_dir" \
    2>&1 | tee "$LOG_ROOT/$id.log"
done

python - "$OUT_ROOT" <<'PY'
import csv
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for path in sorted(root.glob("*/summary.json")):
    with path.open(encoding="utf-8") as stream:
        item = json.load(stream)
    rows.append({
        "config": path.parent.name,
        "validation_score": item["validation_score"],
        "validation_ACC": item["validation_ACC"],
        "validation_average_forgetting": item["validation_average_forgetting"],
    })
rows.sort(key=lambda row: row["validation_score"], reverse=True)
output = root / "search_ranking.csv"
with output.open("w", newline="", encoding="utf-8-sig") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys() if rows else ["config"])
    writer.writeheader()
    writer.writerows(rows)
for rank, row in enumerate(rows, 1):
    print(rank, row)
print(f"ranking saved to {output}")
PY
