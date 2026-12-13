"""Prepare ISRUC-Sleep Cohort III for DualCD-style domain-incremental learning.

Each of the ten subjects becomes one domain.  The script reads the EDF-compatible
``.rec`` recording, selects ten PSG channels, resamples to 100 Hz, creates
non-overlapping 30-second epochs, removes the final 30 noisy epochs, uses expert-1
labels, maps REM 5 to class 4, and writes train/val/test ``.pt`` files.
"""

import argparse
import json
from pathlib import Path

import mne
import numpy as np
import torch


CHANNELS = [
    "C3-A2",
    "C4-A1",
    "F3-A2",
    "F4-A1",
    "O1-A2",
    "O2-A1",
    "LOC-A2",
    "ROC-A1",
    "X1",
    "X2",
]
LABEL_MAP = {0: 0, 1: 1, 2: 2, 3: 3, 4: 3, 5: 4}
EXPECTED_COUNTS = {"train": 6007, "val": 1299, "test": 1283, "total": 8589}


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare ISRUC-S3 for R2R continual learning")
    parser.add_argument("--raw_dir", required=True, help="directory containing subject folders 1..10")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expert", choices=[1, 2], type=int, default=1)
    parser.add_argument("--target_sfreq", type=int, default=100)
    parser.add_argument("--epoch_seconds", type=int, default=30)
    parser.add_argument("--ignore_tail", type=int, default=30)
    parser.add_argument("--normalization", choices=["epoch_zscore", "none"], default="epoch_zscore")
    parser.add_argument("--no_filter", action="store_true")
    return parser.parse_args()


def normalized_name(name):
    return "".join(character for character in name.upper() if character.isalnum())


def resolve_channels(raw):
    available = {normalized_name(name): name for name in raw.ch_names}
    chosen = []
    missing = []
    for requested in CHANNELS:
        actual = available.get(normalized_name(requested))
        if actual is None:
            missing.append(requested)
        else:
            chosen.append(actual)
    if missing:
        raise ValueError(
            f"Missing channels {missing}. Available channels: {raw.ch_names}"
        )
    return chosen


def read_labels(path):
    values = []
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream, 1):
            text = line.strip()
            if not text:
                continue
            try:
                original = int(float(text))
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: invalid label {text!r}") from error
            if original not in LABEL_MAP:
                raise ValueError(f"{path}:{line_number}: unsupported label {original}")
            values.append(LABEL_MAP[original])
    return np.asarray(values, dtype=np.int64)


def epoch_zscore(x):
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x - mean) / np.maximum(std, 1e-6)


def read_subject(subject_dir, subject_id, args):
    rec_path = subject_dir / f"{subject_id}.rec"
    label_path = subject_dir / f"{subject_id}_{args.expert}.txt"
    if not rec_path.is_file() or not label_path.is_file():
        raise FileNotFoundError(f"Missing {rec_path} or {label_path}")

    # ISRUC stores EDF-formatted recordings with a .rec suffix.  MNE 1.6 checks
    # the filename extension before reading, so expose the same bytes through a
    # lightweight .edf symlink instead of duplicating the large recording.
    edf_path = subject_dir / f"{subject_id}.edf"
    if not edf_path.exists():
        try:
            edf_path.symlink_to(rec_path.name)
        except OSError as error:
            raise OSError(
                f"Could not create EDF alias {edf_path} -> {rec_path.name}. "
                "Create the symlink manually or ensure the raw directory is writable."
            ) from error

    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
    chosen = resolve_channels(raw)
    raw.pick(chosen)
    original_sfreq = float(raw.info["sfreq"])

    if not args.no_filter:
        if original_sfreq / 2.0 > 50.5:
            raw.notch_filter(freqs=[50.0], method="iir", verbose="ERROR")
        high = min(49.0, original_sfreq / 2.0 - 0.5)
        raw.filter(l_freq=0.3, h_freq=high, method="iir", verbose="ERROR")

    if int(round(raw.info["sfreq"])) != args.target_sfreq:
        raw.resample(args.target_sfreq, npad="auto", verbose="ERROR")

    data = raw.get_data().astype(np.float32, copy=False)
    labels = read_labels(label_path)
    epoch_length = args.target_sfreq * args.epoch_seconds
    signal_epochs = data.shape[1] // epoch_length
    matched_epochs = min(signal_epochs, len(labels))
    usable_epochs = matched_epochs - args.ignore_tail
    if usable_epochs <= 0:
        raise ValueError(
            f"subject {subject_id}: matched={matched_epochs}, ignore_tail={args.ignore_tail}"
        )

    x = data[:, : usable_epochs * epoch_length]
    x = x.reshape(len(chosen), usable_epochs, epoch_length).transpose(1, 0, 2)
    labels = labels[:usable_epochs]
    if args.normalization == "epoch_zscore":
        x = epoch_zscore(x)
    x = np.ascontiguousarray(x, dtype=np.float32)

    return x, labels, {
        "subject": subject_id,
        "recording": str(rec_path),
        "edf_alias": str(edf_path),
        "label_file": str(label_path),
        "original_sfreq": original_sfreq,
        "selected_channels": chosen,
        "raw_label_count": int(len(read_labels(label_path))),
        "signal_epoch_count": int(signal_epochs),
        "usable_epoch_count": int(usable_epochs),
    }


def split_subject(x, y, subject_id, seed):
    rng = np.random.default_rng(seed + subject_id)
    indices = rng.permutation(len(y))
    n_train = int(0.70 * len(y))
    n_test = int(0.15 * len(y))
    n_val = len(y) - n_train - n_test
    slices = {
        "train": indices[:n_train],
        "val": indices[n_train : n_train + n_val],
        "test": indices[n_train + n_val :],
    }
    return {
        split: {
            "x": torch.from_numpy(x[split_indices]),
            "y": torch.from_numpy(y[split_indices]),
        }
        for split, split_indices in slices.items()
    }


def main():
    args = parse_args()
    raw_dir = Path(args.raw_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    splits = {"train": [], "val": [], "test": []}
    metadata = {
        "dataset": "ISRUC-S3",
        "seed": args.seed,
        "expert": args.expert,
        "target_sfreq": args.target_sfreq,
        "epoch_seconds": args.epoch_seconds,
        "ignore_tail": args.ignore_tail,
        "normalization": args.normalization,
        "filter_enabled": not args.no_filter,
        "requested_channels": CHANNELS,
        "subjects": [],
    }

    for subject_id in range(1, 11):
        print(f"Processing subject {subject_id}/10", flush=True)
        x, y, subject_info = read_subject(raw_dir / str(subject_id), subject_id, args)
        subject_splits = split_subject(x, y, subject_id, args.seed)
        for split in splits:
            splits[split].append(subject_splits[split])
            subject_info[f"{split}_count"] = int(len(subject_splits[split]["y"]))
        metadata["subjects"].append(subject_info)
        print(
            f"subject={subject_id} x={x.shape} labels={np.bincount(y, minlength=5).tolist()} "
            f"train/val/test={subject_info['train_count']}/"
            f"{subject_info['val_count']}/{subject_info['test_count']}",
            flush=True,
        )

    counts = {}
    for split, domains in splits.items():
        path = output_dir / f"{split}.pt"
        torch.save(domains, path)
        counts[split] = int(sum(len(domain["y"]) for domain in domains))
        print(f"Saved {split}: {counts[split]} samples -> {path}")
    counts["total"] = sum(counts.values())
    metadata["counts"] = counts
    metadata["expected_dualcd_counts"] = EXPECTED_COUNTS
    metadata["count_match"] = counts == EXPECTED_COUNTS

    with (output_dir / "metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)

    print("Actual counts:", counts)
    print("DualCD target counts:", EXPECTED_COUNTS)
    print("Exact count match:", counts == EXPECTED_COUNTS)
    if counts != EXPECTED_COUNTS:
        print(
            "WARNING: counts differ from DualCD. Keep the generated files for inspection, "
            "but do not claim an exact data reproduction."
        )


if __name__ == "__main__":
    main()
