"""R2R domain-incremental learning experiment on DualCD-style datasets.

The label space is fixed to the six HAR activities.  A domain is a user group from
DualCD's pre-split train/val/test files.  Domains are learned sequentially without
replaying old HAR samples.  After each domain, all seen test domains are evaluated
and the lower triangular accuracy matrix is saved.

This is an integration/smoke-test entry point, not yet a claim of reproducing the
DualCD paper.  It deliberately exposes sample/domain/epoch limits so the complete
pipeline can be checked before a five-seed full run.
"""

import argparse
import copy
import csv
import inspect
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))


def set_seed(seed):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args():
    parser = argparse.ArgumentParser(
        description="R2R experiment for DualCD-style domain-incremental learning"
    )
    parser.add_argument("--data_dir", required=True, help="directory containing train.pt/val.pt/test.pt")
    parser.add_argument("--dataset_name", default="HAR")
    parser.add_argument(
        "--expected_classes",
        type=int,
        default=0,
        help="fail if the prepared dataset does not contain this many classes; 0 disables the check",
    )
    parser.add_argument("--source_dir", default=".", help="directory containing source_data.dat")
    parser.add_argument(
        "--checkpoint",
        default="./pretrained_model_ckpt/unishape_checkpoint_finetune.pth",
    )
    parser.add_argument("--output_dir", default="./result/har_r2r_smoke")
    parser.add_argument("--cuda", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_domains", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_train_samples", type=int, default=256)
    parser.add_argument("--max_val_samples", type=int, default=128)
    parser.add_argument("--max_test_samples", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--new_num_channels", type=int, default=10)
    parser.add_argument("--query_encoder", choices=["multirocket", "minirocket"], default="multirocket")
    parser.add_argument("--faiss_near_num", type=int, default=20)
    parser.add_argument("--rag_type", default="IVFPQ")
    parser.add_argument("--rag_metric", choices=["COSINE", "IP", "L2"], default="COSINE")
    parser.add_argument("--rag_nlist", type=int, default=256)
    parser.add_argument(
        "--rag_feature_dim",
        type=int,
        default=256,
        help="dimension returned by the R2R knowledge-base retrieval",
    )
    parser.add_argument("--kb_batch_size", type=int, default=2048)
    parser.add_argument("--rebuild_index_each_domain", action="store_true")
    parser.add_argument(
        "--retrieval_audit_samples_per_domain",
        type=int,
        default=0,
        help="after the final domain, trace this many test queries per domain; 0 disables",
    )
    parser.add_argument("--retrieval_audit_neighbors", type=int, default=20)
    parser.add_argument("--data_only", action="store_true", help="only validate HAR files and domain splits")

    # Configuration fields read by the released R2R/UniShape modules.
    parser.add_argument("--in_channels", type=int, default=128)
    parser.add_argument("--window_emb_dim", type=int, default=128)
    parser.add_argument("--window_size", type=int, default=16)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--shape_ratio", type=float, default=0.6)
    parser.add_argument("--shape_alpha", type=float, default=0.05)
    parser.add_argument("--smooth_ratio", type=float, default=0.0)
    parser.add_argument("--scale_len", type=int, default=5)
    parser.add_argument("--psg_fusion_norm", choices=["LayerNorm", "BatchNorm1d"], default="LayerNorm")
    parser.add_argument("--rag_target_total_size", type=int, default=100000)
    return parser.parse_args()


def resolve_project_path(path):
    return path if os.path.isabs(path) else os.path.join(PROJECT_DIR, path)


def torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _first(mapping, names):
    lower = {str(k).lower(): k for k in mapping}
    for name in names:
        if name in lower:
            return mapping[lower[name]]
    return None


def _is_vector(value):
    return torch.is_tensor(value) and value.ndim == 1 or isinstance(value, np.ndarray) and value.ndim == 1


def unpack_split(obj, split_name):
    """Return x, y, domain from common TensorDataset/dict/tuple layouts."""
    if hasattr(obj, "tensors"):
        obj = obj.tensors

    if isinstance(obj, dict):
        x = _first(obj, ["x", "data", "samples", "features", "inputs", "series"])
        y = _first(obj, ["y", "label", "labels", "target", "targets"])
        d = _first(obj, ["domain", "domains", "domain_id", "domain_ids", "user", "users", "subject", "subjects"])
        if x is not None and y is not None and d is not None:
            return x, y, d

        # Some datasets store one record per domain: {domain_id: (x, y)}.
        xs, ys, ds = [], [], []
        for domain_id, value in obj.items():
            try:
                dx, dy, _ = unpack_split(value, split_name)
            except ValueError:
                if isinstance(value, (list, tuple)) and len(value) >= 2:
                    dx, dy = value[0], value[1]
                else:
                    continue
            dx, dy = torch.as_tensor(dx), torch.as_tensor(dy)
            xs.append(dx)
            ys.append(dy)
            ds.append(torch.full((len(dy),), int(domain_id), dtype=torch.long))
        if xs:
            return torch.cat(xs), torch.cat(ys), torch.cat(ds)

    if isinstance(obj, (list, tuple)):
        if (
            len(obj) >= 3
            and not isinstance(obj[1], (dict, list, tuple))
            and not isinstance(obj[2], (dict, list, tuple))
            and _is_vector(torch.as_tensor(obj[1]))
            and _is_vector(torch.as_tensor(obj[2]))
        ):
            return obj[0], obj[1], obj[2]
        if len(obj) == 2 and isinstance(obj[0], (list, tuple)) and len(obj[0]) >= 2:
            return obj[0][0], obj[0][1], obj[1]
        # List of domain records.
        xs, ys, ds = [], [], []
        for domain_id, value in enumerate(obj):
            if isinstance(value, dict):
                dx = _first(value, ["x", "data", "samples", "features", "inputs", "series"])
                dy = _first(value, ["y", "label", "labels", "target", "targets"])
            elif isinstance(value, (list, tuple)) and len(value) >= 2:
                dx, dy = value[0], value[1]
            else:
                continue
            if dx is None or dy is None:
                continue
            dx, dy = torch.as_tensor(dx), torch.as_tensor(dy)
            xs.append(dx)
            ys.append(dy)
            ds.append(torch.full((len(dy),), domain_id, dtype=torch.long))
        if xs:
            return torch.cat(xs), torch.cat(ys), torch.cat(ds)

    raise ValueError(
        f"Cannot unpack {split_name}.pt ({type(obj).__name__}). "
        "Expected data/label/domain tensors or a list/dict of domains."
    )


def canonical_x(x):
    x = torch.as_tensor(x, dtype=torch.float32)
    if x.ndim != 3:
        raise ValueError(f"HAR samples must be 3-D, got {tuple(x.shape)}")
    # DualCD HAR is normally [N, 128, 9]; R2R MV expects [N, channels, length].
    if x.shape[1] > x.shape[2] and x.shape[2] <= 32:
        x = x.transpose(1, 2)
    return x.contiguous()


def load_har(data_dir):
    raw = {}
    for split in ("train", "val", "test"):
        path = os.path.join(data_dir, f"{split}.pt")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        x, y, domain = unpack_split(torch_load(path), split)
        raw[split] = {
            "x": canonical_x(x),
            "y": torch.as_tensor(y, dtype=torch.long).reshape(-1),
            "domain": torch.as_tensor(domain, dtype=torch.long).reshape(-1),
        }
        n = len(raw[split]["y"])
        if len(raw[split]["x"]) != n or len(raw[split]["domain"]) != n:
            raise ValueError(f"{split}: x/y/domain lengths do not match")

    labels = sorted(set(torch.cat([raw[s]["y"] for s in raw]).tolist()))
    domains = sorted(set(torch.cat([raw[s]["domain"] for s in raw]).tolist()))
    label_map = {old: new for new, old in enumerate(labels)}
    domain_map = {old: new for new, old in enumerate(domains)}
    for split in raw:
        raw[split]["y"] = torch.tensor([label_map[int(v)] for v in raw[split]["y"]])
        raw[split]["domain"] = torch.tensor([domain_map[int(v)] for v in raw[split]["domain"]])
    return raw, labels, domains


def print_data_summary(data, original_labels, original_domains, dataset_name):
    print(f"{dataset_name} labels: {original_labels} -> 0..{len(original_labels)-1}")
    print(f"{dataset_name} domains: {original_domains} -> 0..{len(original_domains)-1}")
    for split, values in data.items():
        counts = {d: int((values['domain'] == d).sum()) for d in sorted(values['domain'].unique().tolist())}
        print(
            f"{split}: x={tuple(values['x'].shape)}, y={tuple(values['y'].shape)}, "
            f"domain_counts={counts}"
        )


def select_domain(data, split, domain_id, limit, seed):
    values = data[split]
    indices = torch.where(values["domain"] == domain_id)[0]
    if limit > 0 and len(indices) > limit:
        generator = torch.Generator().manual_seed(seed + domain_id * 101)
        indices = indices[torch.randperm(len(indices), generator=generator)[:limit]]
    return values["x"][indices], values["y"][indices]


def resize_x(x, seq_len):
    if x.shape[-1] == seq_len:
        return x
    return F.interpolate(x, size=seq_len, mode="linear", align_corners=False)


def aggregate_channel_features(features, n_samples, n_channels):
    aggregated = []
    for feature in features:
        feature = feature.detach().float().cpu()
        aggregated.append(feature.reshape(n_samples, n_channels, -1).mean(dim=1))
    return aggregated


class HARDomainDataset(Dataset):
    def __init__(self, x, y, query_features):
        self.x = x.float().cpu()
        self.y = y.long().cpu()
        self.query_features = [f.float().cpu() for f in query_features]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return self.x[index], [feature[index] for feature in self.query_features], self.y[index]


def make_loader(dataset, batch_size, train):
    drop_last = train and len(dataset) > batch_size and len(dataset) % batch_size == 1
    return DataLoader(
        dataset,
        batch_size=min(batch_size, max(1, len(dataset))),
        shuffle=train,
        drop_last=drop_last,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def supported_constructor(cls, candidates):
    # UniShapeMVR2R forwards **kwargs to UniShapeR2R, so collect explicit
    # constructor names across the inheritance chain instead of inspecting only
    # the wrapper signature.
    accepted = set()
    for base in cls.mro():
        signature = inspect.signature(base.__init__)
        accepted.update(
            name
            for name, parameter in signature.parameters.items()
            if name != "self"
            and parameter.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        )
    kwargs = {k: v for k, v in candidates.items() if k in accepted}
    signature = inspect.signature(cls.__init__)
    required = set()
    for base in cls.mro():
        for name, parameter in inspect.signature(base.__init__).parameters.items():
            if (
                name != "self"
                and parameter.default is inspect.Parameter.empty
                and parameter.kind
                not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
            ):
                required.add(name)
    missing = sorted(required.difference(kwargs))
    if missing:
        raise TypeError(f"Missing constructor values for {cls.__name__}: {missing}; signature={signature}")
    return cls(**kwargs)


def build_model(args, num_channels, num_classes, query_dims, device):
    from models.r2r_mv_models import UniShapeMVR2R
    from utils.util import load_pretrained_model

    model = supported_constructor(
        UniShapeMVR2R,
        {
            "config": args,
            "series_size": args.seq_len,
            "in_channels": args.in_channels,
            "window_emb_dim": args.window_emb_dim,
            "out_channels": num_classes,
            "shape_ratio": args.shape_ratio,
            "scale_len": args.scale_len,
            "psg_fusion_norm": args.psg_fusion_norm,
            "window_size": args.window_size,
            "stride": args.stride,
            "pre_training": False,
            "shape_alpha": args.shape_alpha,
            "smooth_ratio": args.smooth_ratio,
            "num_channels": num_channels,
            "original_num_channels": num_channels,
            "new_num_channels": args.new_num_channels,
            "query_feature_dims": query_dims,
            "in_features_raw_m": query_dims[0],
            "in_features_ds2_m": query_dims[1],
            "in_features_ds4_m": query_dims[2],
            "in_features_psg_m": query_dims[3],
            "in_features_gated_m": query_dims[4],
            "rag_feature_dim": args.rag_feature_dim,
            "use_r2r": True,
        },
    )
    checkpoint = resolve_project_path(args.checkpoint)
    if not os.path.isfile(checkpoint):
        raise FileNotFoundError(f"UniShape checkpoint not found: {checkpoint}")
    args.load_checkpoint_path = checkpoint
    loaded = load_pretrained_model(args, model)
    if loaded is not None:
        model = loaded
    return model.to(device)


def forward_r2r(model, x, y, query_features, index_raw):
    output = model(x, y, query_features, index_raw)
    if isinstance(output, (list, tuple)):
        logits = output[0]
        loss = output[1] if len(output) > 1 else None
    else:
        logits, loss = output, None
    if loss is None or not torch.is_tensor(loss) or loss.ndim != 0:
        loss = F.cross_entropy(logits, y)
    return logits, loss


def clone_state(model):
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


@torch.no_grad()
def evaluate(model, loader, device, index_raw):
    model.eval()
    centers = None
    if hasattr(model, "class_proto_centers"):
        centers = model.class_proto_centers.detach().clone()
    correct = total = 0
    for x, query_features, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        query_features = [f.to(device, non_blocking=True) for f in query_features]
        logits, _ = forward_r2r(model, x, y, query_features, index_raw)
        correct += int((logits.argmax(dim=-1) == y).sum())
        total += int(y.numel())
    if centers is not None:
        model.class_proto_centers.data.copy_(centers)
    return correct / max(total, 1)


def train_domain(args, model, train_loader, val_loader, device, index_raw, domain_id):
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = clone_state(model)
    best_val = -1.0
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum = sample_count = correct = 0
        for x, query_features, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            query_features = [f.to(device, non_blocking=True) for f in query_features]
            optimizer.zero_grad(set_to_none=True)
            logits, loss = forward_r2r(model, x, y, query_features, index_raw)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * y.numel()
            correct += int((logits.detach().argmax(dim=-1) == y).sum())
            sample_count += int(y.numel())
        train_loss = loss_sum / max(sample_count, 1)
        train_acc = correct / max(sample_count, 1)
        val_acc = evaluate(model, val_loader, device, index_raw)
        history.append({"domain": domain_id, "epoch": epoch, "train_loss": train_loss, "train_acc": train_acc, "val_acc": val_acc})
        print(
            f"domain={domain_id+1} epoch={epoch}/{args.epochs} "
            f"loss={train_loss:.6f} train_acc={train_acc:.4f} val_acc={val_acc:.4f}",
            flush=True,
        )
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_state = clone_state(model)
            stale = 0
        else:
            stale += 1
        if args.patience > 0 and stale >= args.patience:
            print(f"domain={domain_id+1}: early stop at epoch {epoch}", flush=True)
            break
    model.load_state_dict(best_state)
    return history, best_epoch, best_val


def build_index(args, query_encoder, model, device):
    from utils.util import build_faiss_stream

    kb_path = os.path.join(resolve_project_path(args.source_dir), "source_data.dat")
    if not os.path.isfile(kb_path):
        raise FileNotFoundError(f"R2R knowledge base not found: {kb_path}")
    gpu_id = int(str(args.cuda).split(":")[-1]) if device.type == "cuda" else 0
    print(f"Building fixed R2R index from {kb_path}", flush=True)
    return build_faiss_stream(
        query_encoder,
        model,
        data_path=kb_path,
        device=device,
        batch_size=args.kb_batch_size,
        index_type=args.rag_type,
        metric=args.rag_metric,
        nlist=args.rag_nlist,
        gpu_id=gpu_id,
    )


def run_retrieval_audit(args, model, loaders, domain_ids, device, index_raw):
    if args.retrieval_audit_samples_per_domain <= 0:
        return

    from utils.debug_visualization import save_r2r_snapshot

    output_root = os.path.join(resolve_project_path(args.output_dir), "retrieval_audit")
    os.makedirs(output_root, exist_ok=True)
    kb_path = os.path.join(resolve_project_path(args.source_dir), "source_data.dat")
    manifest = []

    for domain_id in domain_ids:
        dataset = loaders[domain_id]["test"].dataset
        sample_count = min(args.retrieval_audit_samples_per_domain, len(dataset))
        if sample_count <= 0:
            continue
        sample_indices = np.linspace(0, len(dataset) - 1, sample_count, dtype=int)
        for ordinal, sample_index in enumerate(sample_indices):
            sample_dir = os.path.join(
                output_root,
                f"domain_{domain_id + 1:02d}",
                f"sample_{ordinal + 1:02d}_index_{int(sample_index):05d}",
            )
            os.makedirs(sample_dir, exist_ok=True)
            save_r2r_snapshot(
                model,
                dataset,
                index_raw,
                kb_path,
                sample_dir,
                device,
                epoch=len(domain_ids) - 1,
                num_neighbors=args.retrieval_audit_neighbors,
                sample_index=int(sample_index),
                tag="final-test-retrieval-audit",
            )
            manifest.append(
                {
                    "domain": int(domain_id),
                    "sample_index": int(sample_index),
                    "directory": os.path.relpath(sample_dir, output_root),
                }
            )
            print(
                f"retrieval audit: domain={domain_id + 1} sample={sample_index} -> {sample_dir}",
                flush=True,
            )

    with open(os.path.join(output_root, "manifest.json"), "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)
    print(f"Retrieval audit saved to {output_root}", flush=True)


def matrix_metrics(matrix, num_domains):
    final_seen = matrix[num_domains - 1, :num_domains]
    acc = float(np.nanmean(final_seen))
    forgetting = []
    for j in range(num_domains - 1):
        forgetting.append(
            float(np.nanmax(matrix[j:num_domains, j]) - matrix[num_domains - 1, j])
        )
    average_forgetting = float(np.mean(forgetting)) if forgetting else 0.0
    return acc, average_forgetting


def write_matrix(path, matrix, domain_ids):
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["after_domain"] + [f"eval_domain_{d+1}" for d in domain_ids])
        for i, row in enumerate(matrix):
            writer.writerow(
                [domain_ids[i] + 1]
                + ["" if np.isnan(v) else f"{v:.8f}" for v in row]
            )


def save_outputs(args, test_matrix, val_matrix, history, domain_ids, elapsed):
    output_dir = resolve_project_path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    test_matrix_path = os.path.join(output_dir, "test_accuracy_matrix.csv")
    val_matrix_path = os.path.join(output_dir, "validation_accuracy_matrix.csv")
    write_matrix(test_matrix_path, test_matrix, domain_ids)
    write_matrix(val_matrix_path, val_matrix, domain_ids)
    with open(os.path.join(output_dir, "training_history.json"), "w", encoding="utf-8") as stream:
        json.dump(history, stream, indent=2, ensure_ascii=False)
    test_acc, test_forgetting = matrix_metrics(test_matrix, len(domain_ids))
    val_acc, val_forgetting = matrix_metrics(val_matrix, len(domain_ids))
    summary = {
        "domains": [int(d) for d in domain_ids],
        "validation_ACC": val_acc,
        "validation_average_forgetting": val_forgetting,
        "validation_score": val_acc - 0.2 * val_forgetting,
        "test_ACC": test_acc,
        "test_average_forgetting": test_forgetting,
        "ACC": test_acc,
        "average_forgetting": test_forgetting,
        "elapsed_seconds": elapsed,
        "note": "Select hyperparameters with validation_score only; test metrics are for final reporting.",
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
    print(f"Test accuracy matrix saved to {test_matrix_path}")
    print(f"Validation accuracy matrix saved to {val_matrix_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main():
    args = parse_args()
    set_seed(args.seed)
    data_dir = os.path.abspath(args.data_dir)
    data, original_labels, original_domains = load_har(data_dir)
    print_data_summary(data, original_labels, original_domains, args.dataset_name)
    if args.expected_classes > 0 and len(original_labels) != args.expected_classes:
        raise ValueError(
            f"{args.dataset_name}: expected {args.expected_classes} classes, "
            f"found {len(original_labels)}"
        )
    if args.data_only:
        print("Data-only validation completed successfully.")
        return

    from utils.util import PSGQueryGPU

    available_domains = sorted(set(data["train"]["domain"].tolist()))
    domain_ids = available_domains[: args.max_domains] if args.max_domains > 0 else available_domains
    if not domain_ids:
        raise ValueError("No training domains found")
    device = torch.device(args.cuda if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        print("WARNING: CUDA is unavailable; the full R2R smoke test will be slow on CPU.")

    selected = defaultdict(dict)
    limits = {"train": args.max_train_samples, "val": args.max_val_samples, "test": args.max_test_samples}
    for domain_id in domain_ids:
        for split in ("train", "val", "test"):
            x, y = select_domain(data, split, domain_id, limits[split], args.seed)
            if len(y) == 0:
                raise ValueError(f"domain {domain_id}, split {split}: no samples")
            selected[domain_id][split] = (resize_x(x, args.seq_len), y)

    # Fit the non-gradient query encoder once on domain-1 train channels, then freeze it.
    first_x = selected[domain_ids[0]]["train"][0]
    n_channels = int(first_x.shape[1])
    query_encoder = PSGQueryGPU(random_state=args.seed, device=device, type_backbone=args.query_encoder)
    # PSGQueryGPU expects [N, C, L].  Treat every HAR sensor channel as one
    # univariate series, then aggregate the resulting channel features below.
    flat_first = first_x.reshape(-1, 1, args.seq_len).numpy()
    first_features = query_encoder.fit_transform(flat_first)
    selected_features = defaultdict(dict)
    selected_features[domain_ids[0]]["train"] = aggregate_channel_features(
        first_features, len(first_x), n_channels
    )
    for domain_id in domain_ids:
        for split in ("train", "val", "test"):
            if domain_id == domain_ids[0] and split == "train":
                continue
            x = selected[domain_id][split][0]
            flat = x.reshape(-1, 1, args.seq_len).numpy()
            features = query_encoder.transform(flat)
            selected_features[domain_id][split] = aggregate_channel_features(
                features, len(x), n_channels
            )
    query_dims = [int(f.shape[1]) for f in selected_features[domain_ids[0]]["train"]]
    print(f"Query feature dimensions after channel aggregation: {query_dims}")

    loaders = defaultdict(dict)
    for domain_id in domain_ids:
        for split in ("train", "val", "test"):
            x, y = selected[domain_id][split]
            dataset = HARDomainDataset(x, y, selected_features[domain_id][split])
            loaders[domain_id][split] = make_loader(dataset, args.batch_size, split == "train")
            print(f"domain={domain_id+1} {split}: {len(dataset)} samples")

    model = build_model(args, n_channels, len(original_labels), query_dims, device)
    index_raw = build_index(args, query_encoder, model, device)
    test_matrix = np.full((len(domain_ids), len(domain_ids)), np.nan, dtype=np.float64)
    val_matrix = np.full((len(domain_ids), len(domain_ids)), np.nan, dtype=np.float64)
    all_history = []
    start = time.time()
    for step, domain_id in enumerate(domain_ids):
        if step > 0 and args.rebuild_index_each_domain:
            index_raw = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            index_raw = build_index(args, query_encoder, model, device)
        history, best_epoch, best_val = train_domain(
            args,
            model,
            loaders[domain_id]["train"],
            loaders[domain_id]["val"],
            device,
            index_raw,
            domain_id,
        )
        all_history.extend(history)
        print(f"domain={domain_id+1}: restored best val checkpoint, epoch={best_epoch}, val={best_val:.4f}")
        for old_step, test_domain in enumerate(domain_ids[: step + 1]):
            test_accuracy = evaluate(model, loaders[test_domain]["test"], device, index_raw)
            val_accuracy = evaluate(model, loaders[test_domain]["val"], device, index_raw)
            test_matrix[step, old_step] = test_accuracy
            val_matrix[step, old_step] = val_accuracy
            print(
                f"after domain {domain_id+1}: eval domain {test_domain+1} "
                f"val={val_accuracy:.4f} test={test_accuracy:.4f}"
            )
        print("Current validation accuracy matrix:")
        print(np.array2string(val_matrix, precision=4, suppress_small=True))
        print("Current test accuracy matrix:")
        print(np.array2string(test_matrix, precision=4, suppress_small=True))
    run_retrieval_audit(args, model, loaders, domain_ids, device, index_raw)
    save_outputs(
        args,
        test_matrix,
        val_matrix,
        all_history,
        domain_ids,
        time.time() - start,
    )


if __name__ == "__main__":
    main()
