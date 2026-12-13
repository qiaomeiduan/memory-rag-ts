#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

DATA_DIR="${DATA_DIR:-./data/HAR}"
SOURCE_DIR="${SOURCE_DIR:-./source_load_all_bal_10}"
GPU="${GPU:-1}"
OUT_ROOT="${OUT_ROOT:-./result/har_r2r_final}"
LOG_ROOT="${LOG_ROOT:-./logs/har_r2r_final}"

# Replace these defaults with the best validation configuration from search_ranking.csv.
LR="${LR:-5e-4}"
BATCH_SIZE="${BATCH_SIZE:-16}"
TOPK="${TOPK:-20}"
SHAPE_RATIO="${SHAPE_RATIO:-0.6}"
SHAPE_ALPHA="${SHAPE_ALPHA:-0.05}"

mkdir -p "$OUT_ROOT" "$LOG_ROOT"

for seed in 42 43 44 45 46; do
  output_dir="$OUT_ROOT/seed_$seed"
  if [[ -s "$output_dir/summary.json" ]]; then
    echo "[seed $seed] completed; skipping"
    continue
  fi
  echo "[seed $seed] starting full 10-domain run"
  CUDA_VISIBLE_DEVICES="$GPU" python -u main_r2r_har_dil.py \
    --data_dir "$DATA_DIR" \
    --source_dir "$SOURCE_DIR" \
    --checkpoint ./pretrained_model_ckpt/unishape_checkpoint_finetune.pth \
    --cuda cuda:0 \
    --seed "$seed" \
    --max_domains 10 \
    --epochs 100 \
    --patience 15 \
    --batch_size "$BATCH_SIZE" \
    --max_train_samples 0 \
    --max_val_samples 0 \
    --max_test_samples 0 \
    --lr "$LR" \
    --faiss_near_num "$TOPK" \
    --shape_ratio "$SHAPE_RATIO" \
    --shape_alpha "$SHAPE_ALPHA" \
    --output_dir "$output_dir" \
    2>&1 | tee "$LOG_ROOT/seed_$seed.log"
done

python - "$OUT_ROOT" <<'PY'
import csv
import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1])
rows = []
for path in sorted(root.glob("seed_*/summary.json")):
    with path.open(encoding="utf-8") as stream:
        item = json.load(stream)
    rows.append({
        "seed": int(path.parent.name.split("_")[-1]),
        "validation_ACC": item["validation_ACC"],
        "validation_average_forgetting": item["validation_average_forgetting"],
        "validation_score": item["validation_score"],
        "test_ACC": item["test_ACC"],
        "test_average_forgetting": item["test_average_forgetting"],
    })
rows.sort(key=lambda row: row["seed"])
output = root / "five_seed_results.csv"
with output.open("w", newline="", encoding="utf-8-sig") as stream:
    writer = csv.DictWriter(
        stream,
        fieldnames=[
            "seed",
            "validation_ACC",
            "validation_average_forgetting",
            "validation_score",
            "test_ACC",
            "test_average_forgetting",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)
print(*rows, sep="\n")
aggregate = {"num_seeds": len(rows), "seeds": [row["seed"] for row in rows], "metrics": {}}
for metric in [
    "validation_ACC",
    "validation_average_forgetting",
    "validation_score",
    "test_ACC",
    "test_average_forgetting",
]:
    values = [row[metric] for row in rows]
    if not values:
        continue
    aggregate["metrics"][metric] = {
        "mean": statistics.mean(values),
        "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "values": values,
    }
    print(
        f"{metric}: mean={aggregate['metrics'][metric]['mean']:.6f}, "
        f"sample_std={aggregate['metrics'][metric]['sample_std']:.6f}"
    )
aggregate_path = root / "five_seed_summary.json"
with aggregate_path.open("w", encoding="utf-8") as stream:
    json.dump(aggregate, stream, indent=2, ensure_ascii=False)
print(f"results saved to {output}")
print(f"aggregate summary saved to {aggregate_path}")
PY
