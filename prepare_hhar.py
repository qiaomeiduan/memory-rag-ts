"""Prepare UCI HHAR phone accelerometer data for R2R continual learning.

The raw CSV contains synchronized recordings from several phones.  This script
selects one physical device, removes unlabeled rows, sorts each user by sensor
time, splits continuous single-label runs into fixed-length windows, and saves
DualCD-style train/val/test files.  Each of users a..i is one domain.

The exact device, stride, normalization and split seed used by DualCD were not
published.  They are therefore explicit command-line options and are recorded
in metadata.json instead of being hidden assumptions.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch


LABEL_MAP = {
    "bike": 0,
    "sit": 1,
    "stand": 2,
    "walk": 3,
    "stairsup": 4,
    "stairsdown": 5,
}
EXPECTED_USERS = list("abcdefghi")
EXPECTED_COUNTS = {"train": 10336, "val": 2214, "test": 2222, "total": 14772}
CSV_COLUMNS = ["Creation_Time", "x", "y", "z", "User", "Device", "gt"]


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare HHAR for R2R continual learning")
    parser.add_argument("--raw_csv", required=True, help="path to Phones_accelerometer.csv")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--device",
        default="s3mini_1",
        help="one physical phone device; do not merge synchronized devices",
    )
    parser.add_argument("--window_size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--chunk_size", type=int, default=500000)
    parser.add_argument(
        "--max_gap_factor",
        type=float,
        default=10.0,
        help="start a new run when the timestamp gap exceeds this times the median interval",
    )
    parser.add_argument(
        "--normalization",
        choices=["window_zscore", "none"],
        default="window_zscore",
    )
    return parser.parse_args()


def load_selected_device(path, device, chunk_size):
    frames = []
    raw_rows = 0
    selected_rows = 0

    for block_number, chunk in enumerate(
        pd.read_csv(
            path,
            usecols=CSV_COLUMNS,
            chunksize=chunk_size,
            low_memory=False,
        ),
        start=1,
    ):
        raw_rows += len(chunk)
        chunk["Device"] = chunk["Device"].astype("string").str.strip()
        chunk = chunk.loc[chunk["Device"] == device].copy()
        if chunk.empty:
            print(
                f"block={block_number} raw_rows={raw_rows:,} selected_rows={selected_rows:,}",
                flush=True,
            )
            continue

        chunk["User"] = chunk["User"].astype("string").str.strip().str.lower()
        chunk["gt"] = chunk["gt"].astype("string").str.strip().str.lower()
        chunk = chunk.loc[
            chunk["User"].isin(EXPECTED_USERS)
            & chunk["gt"].isin(LABEL_MAP)
        ].copy()

        for column in ["Creation_Time", "x", "y", "z"]:
            chunk[column] = pd.to_numeric(chunk[column], errors="coerce")
        chunk = chunk.dropna(subset=["Creation_Time", "x", "y", "z"])

        if not chunk.empty:
            frames.append(chunk[CSV_COLUMNS])
            selected_rows += len(chunk)

        print(
            f"block={block_number} raw_rows={raw_rows:,} selected_rows={selected_rows:,}",
            flush=True,
        )

    if not frames:
        raise ValueError(f"No valid rows found for device {device!r} in {path}")

    data = pd.concat(frames, ignore_index=True)
    data.sort_values(["User", "Creation_Time"], kind="mergesort", inplace=True)
    data.reset_index(drop=True, inplace=True)
    return data, raw_rows, selected_rows


def normalize_window(window, method):
    window = np.asarray(window, dtype=np.float32)
    if method == "window_zscore":
        mean = window.mean(axis=1, keepdims=True)
        std = window.std(axis=1, keepdims=True)
        window = (window - mean) / np.maximum(std, 1e-6)
    return np.ascontiguousarray(window, dtype=np.float32)


def user_windows(frame, args):
    timestamps = frame["Creation_Time"].to_numpy(dtype=np.float64)
    labels = frame["gt"].to_numpy(dtype=str)
    values = frame[["x", "y", "z"]].to_numpy(dtype=np.float32)

    positive_deltas = np.diff(timestamps)
    positive_deltas = positive_deltas[positive_deltas > 0]
    if len(positive_deltas) == 0:
        raise ValueError("No increasing timestamps were found")
    median_interval = float(np.median(positive_deltas))
    maximum_gap = median_interval * args.max_gap_factor

    boundary = np.zeros(len(frame), dtype=bool)
    boundary[0] = True
    if len(frame) > 1:
        deltas = np.diff(timestamps)
        boundary[1:] = (
            (labels[1:] != labels[:-1])
            | (deltas <= 0)
            | (deltas > maximum_gap)
        )

    starts = np.flatnonzero(boundary)
    ends = np.r_[starts[1:], len(frame)]
    windows = []
    targets = []
    run_lengths = []

    for run_start, run_end in zip(starts, ends):
        run_length = int(run_end - run_start)
        run_lengths.append(run_length)
        if run_length < args.window_size:
            continue
        label = LABEL_MAP[labels[run_start]]
        final_start = run_end - args.window_size
        for start in range(run_start, final_start + 1, args.stride):
            # Convert [length, 3] into R2R's [channels, length].
            window = values[start : start + args.window_size].T
            windows.append(normalize_window(window, args.normalization))
            targets.append(label)

    if not windows:
        raise ValueError("No windows were produced for this user")

    return (
        np.stack(windows),
        np.asarray(targets, dtype=np.int64),
        {
            "median_timestamp_interval": median_interval,
            "maximum_allowed_gap": maximum_gap,
            "num_continuous_label_runs": len(run_lengths),
            "longest_run": max(run_lengths),
        },
    )


def split_user(x, y, domain_id, seed):
    rng = np.random.default_rng(seed + domain_id)
    indices = rng.permutation(len(y))
    n_train = int(0.70 * len(y))
    n_test = int(0.15 * len(y))
    n_val = len(y) - n_train - n_test
    split_indices = {
        "train": indices[:n_train],
        "val": indices[n_train : n_train + n_val],
        "test": indices[n_train + n_val :],
    }
    return {
        split: {
            "x": torch.from_numpy(x[selected]),
            "y": torch.from_numpy(y[selected]),
        }
        for split, selected in split_indices.items()
    }


def label_counts(y):
    counts = np.bincount(y, minlength=len(LABEL_MAP))
    return {
        label: int(counts[index])
        for label, index in LABEL_MAP.items()
    }


def main():
    args = parse_args()
    raw_csv = Path(args.raw_csv).resolve()
    output_dir = Path(args.output_dir).resolve()
    if not raw_csv.is_file():
        raise FileNotFoundError(raw_csv)
    if args.window_size <= 0 or args.stride <= 0:
        raise ValueError("window_size and stride must be positive")
    if args.max_gap_factor <= 0:
        raise ValueError("max_gap_factor must be positive")

    print(f"Reading {raw_csv}", flush=True)
    print(f"Selecting device {args.device!r}", flush=True)
    data, raw_rows, selected_rows = load_selected_device(
        raw_csv, args.device, args.chunk_size
    )

    users = sorted(data["User"].unique().tolist())
    if users != EXPECTED_USERS:
        raise ValueError(f"Expected users {EXPECTED_USERS}, found {users}")

    splits = {"train": [], "val": [], "test": []}
    metadata = {
        "dataset": "HHAR",
        "raw_csv": str(raw_csv),
        "device": args.device,
        "window_size": args.window_size,
        "stride": args.stride,
        "seed": args.seed,
        "normalization": args.normalization,
        "max_gap_factor": args.max_gap_factor,
        "label_map": LABEL_MAP,
        "domain_map": {user: index for index, user in enumerate(users)},
        "raw_csv_rows": int(raw_rows),
        "selected_valid_rows": int(selected_rows),
        "users": [],
        "reproduction_note": (
            "DualCD did not publish its exact HHAR device, stride, normalization, "
            "or split seed. These files record the explicit choices used here."
        ),
    }

    for domain_id, user in enumerate(users):
        frame = data.loc[data["User"] == user]
        x, y, run_info = user_windows(frame, args)
        user_splits = split_user(x, y, domain_id, args.seed)
        user_info = {
            "user": user,
            "domain_id": domain_id,
            "valid_rows": int(len(frame)),
            "windows": int(len(y)),
            "window_shape": list(x.shape[1:]),
            "label_counts": label_counts(y),
            **run_info,
        }
        for split in splits:
            splits[split].append(user_splits[split])
            user_info[f"{split}_count"] = int(len(user_splits[split]["y"]))
        metadata["users"].append(user_info)
        print(
            f"user={user} domain={domain_id} rows={len(frame):,} windows={len(y):,} "
            f"train/val/test={user_info['train_count']}/"
            f"{user_info['val_count']}/{user_info['test_count']} "
            f"labels={user_info['label_counts']}",
            flush=True,
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split, domains in splits.items():
        path = output_dir / f"{split}.pt"
        torch.save(domains, path)
        counts[split] = int(sum(len(domain["y"]) for domain in domains))
        print(f"Saved {split}: {counts[split]:,} samples -> {path}")
    counts["total"] = sum(counts.values())

    metadata["counts"] = counts
    metadata["expected_dualcd_counts"] = EXPECTED_COUNTS
    metadata["exact_count_match"] = counts == EXPECTED_COUNTS
    metadata["overall_label_counts"] = dict(
        Counter(
            label
            for user in metadata["users"]
            for label, count in user["label_counts"].items()
            for _ in range(count)
        )
    )

    metadata_path = output_dir / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)

    print("Actual counts:", counts)
    print("DualCD table counts:", EXPECTED_COUNTS)
    print("Exact count match:", counts == EXPECTED_COUNTS)
    print(f"Metadata saved to {metadata_path}")
    if counts != EXPECTED_COUNTS:
        print(
            "WARNING: sample counts differ from the DualCD table. The generated "
            "dataset is usable, but should not be described as an exact data reproduction."
        )


if __name__ == "__main__":
    main()
