"""Aggregate per-query R2R retrieval traces into label/dataset distributions."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit_dir", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    root = Path(args.audit_dir).resolve()
    paths = sorted(root.rglob("04_retrieval_epoch_*.json"))
    if not paths:
        raise FileNotFoundError(f"No retrieval JSON files found under {root}")

    overall_labels = Counter()
    overall_datasets = Counter()
    by_target_label = defaultdict(lambda: {"queries": 0, "labels": Counter(), "datasets": Counter()})
    rows = []
    metadata_notes = set()

    for path in paths:
        with path.open(encoding="utf-8") as stream:
            item = json.load(stream)
        target = int(item["target_true_class"])
        predicted = int(item["target_predicted_class"])
        ids = item.get("neighbor_ids_used_by_model") or []
        values = item.get("neighbor_faiss_values_used_by_model") or []
        labels = item.get("neighbor_source_labels")
        dataset_ids = item.get("neighbor_source_dataset_ids")
        dataset_names = item.get("neighbor_source_dataset_names")
        note = (item.get("knowledge_base_metadata") or {}).get("dataset_name_note")
        if note:
            metadata_notes.add(note)

        by_target_label[target]["queries"] += 1
        for rank, kb_id in enumerate(ids, 1):
            source_label = labels[rank - 1] if labels and rank <= len(labels) else None
            source_dataset_id = (
                dataset_ids[rank - 1] if dataset_ids and rank <= len(dataset_ids) else None
            )
            source_dataset_name = (
                dataset_names[rank - 1]
                if dataset_names and rank <= len(dataset_names)
                else None
            )
            dataset_key = source_dataset_name
            if dataset_key is None and source_dataset_id is not None:
                dataset_key = f"dataset_id_{source_dataset_id}"
            if source_label is not None:
                overall_labels[str(source_label)] += 1
                by_target_label[target]["labels"][str(source_label)] += 1
            if dataset_key is not None:
                overall_datasets[dataset_key] += 1
                by_target_label[target]["datasets"][dataset_key] += 1
            rows.append(
                {
                    "trace": str(path.relative_to(root)),
                    "target_true_class": target,
                    "target_predicted_class": predicted,
                    "rank": rank,
                    "kb_id": int(kb_id),
                    "faiss_value": values[rank - 1] if rank <= len(values) else None,
                    "source_label_id": source_label,
                    "source_dataset_id": source_dataset_id,
                    "source_dataset_name": source_dataset_name,
                }
            )

    summary = {
        "query_count": len(paths),
        "retrieval_row_count": len(rows),
        "overall_source_label_counts": dict(overall_labels.most_common()),
        "overall_source_dataset_counts": dict(overall_datasets.most_common()),
        "by_target_class": {
            str(target): {
                "query_count": values["queries"],
                "source_label_counts": dict(values["labels"].most_common()),
                "source_dataset_counts": dict(values["datasets"].most_common()),
            }
            for target, values in sorted(by_target_label.items())
        },
        "metadata_notes": sorted(metadata_notes),
    }

    with (root / "retrieval_summary.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
    with (root / "retrieval_neighbors.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Saved {root / 'retrieval_summary.json'}")
    print(f"Saved {root / 'retrieval_neighbors.csv'}")


if __name__ == "__main__":
    main()
