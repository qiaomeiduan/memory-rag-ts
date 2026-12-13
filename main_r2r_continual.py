"""Continual A->B fine-tuning for the preliminary experiment in R2R Tables 6/14.

The public R2R repository does not include the continual-learning entry point.  This
script makes the protocol explicit: train on A, evaluate A (Acc A1), continue from
the A checkpoint on B without resetting the model, then evaluate A again (Acc A2).
It supports the parameter-only UniShape control and R2R transfer.
"""

import argparse
import csv
import os
import time

import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset

from datapre.preprocessing import load_30newdata_raw_spilt
from models.unishapemodel_r2r import UniShapeR2R
from utils.util import PSGQueryGPU, build_faiss_stream, load_pretrained_model, set_seed_all
from utils.util_fast import getInteSet_fast


PROJECT_DIR = os.path.abspath(os.path.dirname(__file__))
LEARNING_RATES = [1e-3, 5e-4, 2e-3, 5e-3, 1e-2]


class TaskDataset(Dataset):
    def __init__(self, x, y, query_features=None):
        self.x = torch.from_numpy(np.asarray(x, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))
        self.query_features = None
        if query_features is not None:
            self.query_features = [feature.detach().float().cpu() for feature in query_features]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        if self.query_features is None:
            return self.x[index], self.y[index]
        return self.x[index], [feature[index] for feature in self.query_features], self.y[index]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_a", required=True)
    parser.add_argument("--dataset_b", required=True)
    parser.add_argument("--method", choices=["parameter", "r2r"], required=True)
    parser.add_argument("--dataroot", default="./30NewDatasets")
    parser.add_argument("--source_dir", default=".")
    parser.add_argument(
        "--finetune_checkpoint_path",
        default="./pretrained_model_ckpt/unishape_checkpoint_finetune.pth",
    )
    parser.add_argument("--save_path", default="continual_table6.csv")
    parser.add_argument("--checkpoint_dir", default="continual_checkpoints")
    parser.add_argument("--cuda", default="cuda:0")
    parser.add_argument("--random_seed", type=int, default=42)
    parser.add_argument("--epoch_a", type=int, default=300)
    parser.add_argument("--epoch_b", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--ensemble_num_model", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--shape_ratio", type=float, default=0.3)
    parser.add_argument("--shape_alpha", type=float, default=0.05)
    parser.add_argument("--smooth_ratio", type=float, default=0.0)
    parser.add_argument("--psg_fusion_norm", choices=["LayerNorm", "BatchNorm1d"], default="LayerNorm")
    parser.add_argument("--faiss_near_num", type=int, default=20)
    parser.add_argument("--rag_type", default="IVFPQ")
    parser.add_argument("--rag_metric", default="COSINE", choices=["COSINE", "IP", "L2"])
    parser.add_argument("--rag_nlist", type=int, default=256)
    parser.add_argument("--rag_target_total_size", type=int, default=100000)
    parser.add_argument("--rag_refresh", type=int, default=50)
    parser.add_argument("--kb_batch_size", type=int, default=8192)
    parser.add_argument("--log_every", type=int, default=10)
    return parser.parse_args()


def resolve_path(path, under_result=False):
    if os.path.isabs(path):
        return path
    if under_result:
        return os.path.join(PROJECT_DIR, "result", path)
    return os.path.join(PROJECT_DIR, path)


def load_task(dataroot, name):
    train_x, train_y, test_x, test_y, num_classes = load_30newdata_raw_spilt(dataroot, name)
    train_x = np.asarray(train_x, dtype=np.float32)
    test_x = np.asarray(test_x, dtype=np.float32)
    if train_x.ndim != 3 or test_x.ndim != 3:
        raise ValueError(f"{name}: expected equal-length univariate .ts arrays, got {train_x.shape}")

    # A and B must share one architecture, so both TSFM and query inputs use length 512.
    train_x = np.squeeze(getInteSet_fast(train_x, resize="512"), axis=1).astype(np.float32)
    test_x = np.squeeze(getInteSet_fast(test_x, resize="512"), axis=1).astype(np.float32)

    encoder = LabelEncoder().fit(np.concatenate([train_y, test_y]))
    train_y = encoder.transform(train_y).astype(np.int64)
    test_y = encoder.transform(test_y).astype(np.int64)
    return {
        "name": name,
        "train_x": train_x,
        "train_y": train_y,
        "test_x": test_x,
        "test_y": test_y,
        "num_classes": num_classes,
    }


def features_to_cpu(features):
    return [feature.detach().float().cpu() for feature in features]


def clone_states(models):
    return [
        {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        for model in models
    ]


def restore_states(models, states):
    for model, state in zip(models, states):
        model.load_state_dict(state)


def make_loader(task, split, features, batch_size, train=False):
    dataset = TaskDataset(task[f"{split}_x"], task[f"{split}_y"], features)
    # Every model contains BatchNorm layers; avoid a one-sample final training batch.
    drop_last = train and len(dataset) > batch_size and len(dataset) % batch_size == 1
    return DataLoader(
        dataset,
        batch_size=min(batch_size, max(len(dataset), 1)),
        shuffle=False,
        drop_last=drop_last,
        num_workers=0,
    )


def move_batch(batch, device, use_r2r):
    if use_r2r:
        x, features, y = batch
        return x.to(device), [f.to(device) for f in features], y.to(device)
    x, y = batch
    return x.to(device), None, y.to(device)


@torch.no_grad()
def evaluate(models, loader, device, use_r2r, index_raw):
    correct = 0
    total = 0
    # The released model updates prototype centers inside forward even in eval mode.
    # Preserve them so evaluation itself cannot change the continual learner.
    centers = [model.class_proto_centers.detach().clone() for model in models]
    for model in models:
        model.eval()
    for batch in loader:
        x, features, y = move_batch(batch, device, use_r2r)
        probabilities = []
        for model in models:
            logits, _ = model(x, y, features, index_raw if use_r2r else None)
            probabilities.append(torch.softmax(logits, dim=-1))
        prediction = torch.stack(probabilities).mean(dim=0).argmax(dim=-1)
        correct += int((prediction == y).sum().item())
        total += int(y.numel())
    for model, center in zip(models, centers):
        model.class_proto_centers.data.copy_(center)
    return correct / max(total, 1)


def make_optimizers(models, weight_decay):
    return [
        torch.optim.AdamW(model.parameters(), lr=LEARNING_RATES[i], weight_decay=weight_decay)
        for i, model in enumerate(models)
    ]


def build_index(args, query_encoder, model, device, kb_path):
    print(f"Building R2R index from {kb_path}", flush=True)
    return build_faiss_stream(
        query_encoder,
        model,
        data_path=kb_path,
        device=device,
        batch_size=args.kb_batch_size,
        index_type=args.rag_type,
        metric=args.rag_metric,
        nlist=args.rag_nlist,
        gpu_id=args.rag_gpu_id,
    )


def train_stage(args, stage, models, loader, epochs, device, use_r2r, query_encoder, kb_path):
    optimizers = make_optimizers(models, args.weight_decay)
    best_loss = float("inf")
    best_epoch = -1
    best_states = clone_states(models)
    index_raw = None

    print(f"Stage {stage} started: {epochs} epochs", flush=True)
    for epoch in range(epochs):
        if use_r2r and (index_raw is None or (args.rag_refresh > 0 and epoch % args.rag_refresh == 0)):
            index_raw = None
            torch.cuda.empty_cache()
            index_raw = build_index(args, query_encoder, models[-1], device, kb_path)

        epoch_loss = 0.0
        epoch_samples = 0
        for model, optimizer in zip(models, optimizers):
            model.train()
            for batch in loader:
                x, features, y = move_batch(batch, device, use_r2r)
                optimizer.zero_grad(set_to_none=True)
                _, loss = model(x, y, features, index_raw if use_r2r else None)
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item()) * y.numel()
                epoch_samples += int(y.numel())

        mean_loss = epoch_loss / max(epoch_samples, 1)
        if mean_loss < best_loss:
            best_loss = mean_loss
            best_epoch = epoch
            best_states = clone_states(models)
        if epoch == 0 or (epoch + 1) % args.log_every == 0 or epoch + 1 == epochs:
            print(
                f"Stage {stage} epoch {epoch + 1}/{epochs}: train_loss={mean_loss:.6f}, "
                f"best_epoch={best_epoch + 1}",
                flush=True,
            )

    restore_states(models, best_states)
    if use_r2r:
        index_raw = None
        torch.cuda.empty_cache()
        index_raw = build_index(args, query_encoder, models[-1], device, kb_path)
    print(
        f"Stage {stage} restored minimum-training-loss checkpoint from epoch {best_epoch + 1}",
        flush=True,
    )
    return index_raw, best_epoch, best_loss


def save_row(args, row):
    path = resolve_path(args.save_path, under_result=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    exists = os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=row.keys())
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    print(f"Result saved to {path}", flush=True)


def main():
    args = parse_args()
    set_seed_all(args.random_seed)
    device = torch.device(args.cuda if torch.cuda.is_available() else "cpu")
    args.rag_gpu_id = int(args.cuda.split(":")[-1])
    use_r2r = args.method == "r2r"

    dataroot = resolve_path(args.dataroot)
    task_a = load_task(dataroot, args.dataset_a)
    task_b = load_task(dataroot, args.dataset_b)
    if task_a["num_classes"] != task_b["num_classes"]:
        raise ValueError(
            f"A and B need the same classifier size, got {task_a['num_classes']} and "
            f"{task_b['num_classes']}"
        )
    num_classes = task_a["num_classes"]
    print(
        f"Protocol: {args.dataset_a} -> {args.dataset_b}; method={args.method}; "
        f"classes={num_classes}; device={device}",
        flush=True,
    )
    print(
        f"A train/test={len(task_a['train_y'])}/{len(task_a['test_y'])}; "
        f"B train/test={len(task_b['train_y'])}/{len(task_b['test_y'])}",
        flush=True,
    )

    query_encoder = None
    a_train_features = a_test_features = b_train_features = b_test_features = None
    if use_r2r:
        # Fit once on A-train, then keep the gradient-free query encoder fixed across A->B.
        query_encoder = PSGQueryGPU(
            random_state=args.random_seed, device=device, type_backbone="multirocket"
        )
        a_train_features = features_to_cpu(query_encoder.fit_transform(task_a["train_x"]))
        a_test_features = features_to_cpu(query_encoder.transform(task_a["test_x"]))
        b_train_features = features_to_cpu(query_encoder.transform(task_b["train_x"]))
        b_test_features = features_to_cpu(query_encoder.transform(task_b["test_x"]))

    a_train_loader = make_loader(task_a, "train", a_train_features, args.batch_size, train=True)
    a_test_loader = make_loader(task_a, "test", a_test_features, args.batch_size)
    b_train_loader = make_loader(task_b, "train", b_train_features, args.batch_size, train=True)
    b_test_loader = make_loader(task_b, "test", b_test_features, args.batch_size)

    args.load_checkpoint_path = resolve_path(args.finetune_checkpoint_path)
    query_feature_dims = (
        [int(feature.shape[1]) for feature in a_train_features]
        if use_r2r
        else [1, 1, 1, 1, 1]
    )
    print(f"Query feature dimensions: {query_feature_dims}", flush=True)
    models = []
    for i in range(args.ensemble_num_model):
        set_seed_all(args.random_seed + i)
        model = UniShapeR2R(
            config=args,
            series_size=512,
            in_channels=128,
            window_emb_dim=128,
            out_channels=num_classes,
            window_size=16,
            stride=16,
            pre_training=False,
            shape_alpha=args.shape_alpha,
            shape_ratio=args.shape_ratio,
            scale_len=4,
            psg_fusion_norm=args.psg_fusion_norm,
            in_features_raw_m=query_feature_dims[0],
            in_features_ds2_m=query_feature_dims[1],
            in_features_ds4_m=query_feature_dims[2],
            in_features_psg_m=query_feature_dims[3],
            in_features_gated_m=query_feature_dims[4],
            rag_feature_dim=256,
            smooth_ratio=args.smooth_ratio,
        )
        model = load_pretrained_model(args, model).to(device)
        models.append(model)

    kb_dir = f"source_load_all_bal_{args.rag_target_total_size // 10000}"
    kb_path = os.path.join(resolve_path(args.source_dir), kb_dir, "source_data.dat")
    if use_r2r and not os.path.isfile(kb_path):
        raise FileNotFoundError(kb_path)

    start = time.time()
    index_a, best_epoch_a, best_loss_a = train_stage(
        args,
        "A",
        models,
        a_train_loader,
        args.epoch_a,
        device,
        use_r2r,
        query_encoder,
        kb_path,
    )
    acc_a1 = evaluate(models, a_test_loader, device, use_r2r, index_a)
    print(f"Acc A1 ({args.dataset_a} after A) = {acc_a1:.6f}", flush=True)

    checkpoint_dir = resolve_path(args.checkpoint_dir)
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_path = os.path.join(
        checkpoint_dir,
        f"{args.method}_{args.dataset_a}_to_{args.dataset_b}_seed{args.random_seed}_after_A.pt",
    )
    torch.save(
        {
            "model_states": clone_states(models),
            "dataset_a": args.dataset_a,
            "dataset_b": args.dataset_b,
            "method": args.method,
            "seed": args.random_seed,
            "acc_a1": acc_a1,
        },
        checkpoint_path,
    )
    print(f"Stage A checkpoint saved to {checkpoint_path}", flush=True)

    # Critical continual-learning step: models are NOT re-created or reloaded here.
    print("Stage B continues directly from the restored Stage A checkpoint (no reset).", flush=True)
    index_b, best_epoch_b, best_loss_b = train_stage(
        args,
        "B",
        models,
        b_train_loader,
        args.epoch_b,
        device,
        use_r2r,
        query_encoder,
        kb_path,
    )
    acc_a2 = evaluate(models, a_test_loader, device, use_r2r, index_b)
    acc_b = evaluate(models, b_test_loader, device, use_r2r, index_b)
    forgetting = acc_a1 - acc_a2
    elapsed = time.time() - start

    print(f"Acc A2 ({args.dataset_a} after B) = {acc_a2:.6f}", flush=True)
    print(f"Acc B  ({args.dataset_b} after B) = {acc_b:.6f}", flush=True)
    print(f"Forgetting = Acc A1 - Acc A2 = {forgetting:.6f}", flush=True)

    final_checkpoint_path = os.path.join(
        checkpoint_dir,
        f"{args.method}_{args.dataset_a}_to_{args.dataset_b}_seed{args.random_seed}_after_B.pt",
    )
    torch.save(
        {
            "model_states": clone_states(models),
            "dataset_a": args.dataset_a,
            "dataset_b": args.dataset_b,
            "method": args.method,
            "seed": args.random_seed,
            "acc_a1": acc_a1,
            "acc_a2": acc_a2,
            "acc_b_after_b": acc_b,
            "forgetting": forgetting,
        },
        final_checkpoint_path,
    )
    print(f"Stage B checkpoint saved to {final_checkpoint_path}", flush=True)

    row = {
        "method": args.method,
        "seed": args.random_seed,
        "dataset_a": args.dataset_a,
        "dataset_b": args.dataset_b,
        "num_classes": num_classes,
        "acc_a1": f"{acc_a1:.6f}",
        "acc_a2": f"{acc_a2:.6f}",
        "forgetting": f"{forgetting:.6f}",
        "acc_b_after_b": f"{acc_b:.6f}",
        "best_epoch_a": best_epoch_a + 1,
        "best_epoch_b": best_epoch_b + 1,
        "best_train_loss_a": f"{best_loss_a:.8f}",
        "best_train_loss_b": f"{best_loss_b:.8f}",
        "epoch_a": args.epoch_a,
        "epoch_b": args.epoch_b,
        "ensemble": args.ensemble_num_model,
        "elapsed_seconds": f"{elapsed:.2f}",
    }
    save_row(args, row)
    print("Continual experiment finished.", flush=True)


if __name__ == "__main__":
    main()
