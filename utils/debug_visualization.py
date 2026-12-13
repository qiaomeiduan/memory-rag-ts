"""Visual diagnostics for the R2R fine-tuning pipeline.

These helpers are intentionally kept outside the model and training code so the
paper-reproduction path remains unchanged unless ``--debug_visualize`` is used.
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


FEATURE_NAMES = ("raw", "downsample x2", "downsample x4", "shape stats", "gated")


def _as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().float().cpu().numpy()
    return np.asarray(value)


def _series(value):
    return _as_numpy(value).reshape(-1)


def _standardize(value):
    value = np.asarray(value, dtype=np.float32)
    std = float(value.std())
    if std == 0.0:
        std = 1.0
    return (value - float(value.mean())) / std


def _compress_vector(value, bins=128):
    """Mean-pool an arbitrary feature vector to a fixed visualization width."""
    value = _series(value)
    if value.size <= bins:
        result = np.zeros(bins, dtype=np.float32)
        result[: value.size] = value
        return result
    edges = np.linspace(0, value.size, bins + 1, dtype=np.int64)
    return np.asarray([value[edges[i] : edges[i + 1]].mean() for i in range(bins)])


def _vector_summary(value, preview=8):
    """Return a compact, JSON-safe description without discarding the full array."""
    array = _as_numpy(value)
    flat = array.reshape(-1).astype(np.float64, copy=False)
    if flat.size == 0:
        return {"shape": list(array.shape), "elements": 0, "first_values": []}
    return {
        "shape": list(array.shape),
        "elements": int(flat.size),
        "mean": float(flat.mean()),
        "std": float(flat.std()),
        "min": float(flat.min()),
        "max": float(flat.max()),
        "l2_norm": float(np.linalg.norm(flat)),
        "first_values": flat[:preview].tolist(),
    }


def _parameter_group(name):
    if name.startswith(("unit_scale_list", "unit_scale_list_finetune", "inceptime_token",
                        "transformer_enc", "layer_norm", "drop_token")):
        return "unishape_backbone"
    if name.startswith("m_projection"):
        return "query_projection"
    if name.startswith("rag_proj"):
        return "retrieval_projection"
    if name.startswith("tri_fusion"):
        return "tri_fusion"
    if name.startswith("fc."):
        return "classifier"
    if name.startswith(("fc_token_shape", "attention_head", "class_proto_centers")):
        return "shape_prototype_head"
    return "other"


def save_loss_guide(output_dir, config):
    guide = {
        "formula": "total = classification_ce + shape_alpha * shape_prototype (when shape_ratio > 0)",
        "configured_values": {
            "shape_alpha": float(config.shape_alpha),
            "shape_ratio": float(config.shape_ratio),
            "label_smoothing": float(config.smooth_ratio),
        },
        "components": {
            "classification_ce": (
                "Cross entropy between target-dataset class logits and true labels; "
                "the configured label smoothing is applied."
            ),
            "shape_prototype": (
                "For high-attention shape tokens, cross entropy over cosine similarity "
                "to learned class prototype centers."
            ),
            "weighted_shape": "shape_alpha * shape_prototype; this is the term added to CE.",
            "total": "The scalar differentiated by backward().",
        },
        "retrieval_loss": None,
        "retrieval_explanation": (
            "R2R has no standalone retrieval loss. FAISS search uses the detached query and is "
            "non-differentiable. rag_proj and tri_fusion learn indirectly through downstream losses."
        ),
    }
    path = os.path.join(output_dir, "00_loss_guide.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(guide, f, ensure_ascii=False, indent=2)
    print("[debug] loss formula:", guide["formula"])
    print("[debug] retrieval loss: none; retrieval/fusion learn through downstream losses")


def save_model_parameter_summary(model, output_dir):
    groups = {}
    parameters = []
    for name, parameter in model.named_parameters():
        group = _parameter_group(name)
        count = int(parameter.numel())
        entry = groups.setdefault(group, {"total": 0, "trainable": 0, "tensors": 0})
        entry["total"] += count
        entry["trainable"] += count if parameter.requires_grad else 0
        entry["tensors"] += 1
        parameters.append({
            "name": name,
            "group": group,
            "shape": list(parameter.shape),
            "elements": count,
            "trainable": bool(parameter.requires_grad),
        })
    summary = {
        "total_parameters": sum(item["elements"] for item in parameters),
        "trainable_parameters": sum(
            item["elements"] for item in parameters if item["trainable"]
        ),
        "groups": groups,
        "parameters": parameters,
    }
    path = os.path.join(output_dir, "00_model_parameters.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[debug] trainable parameter groups:")
    for name, values in groups.items():
        print("  - {}: {:,}".format(name, values["trainable"]))


def collect_gradient_summary(model):
    groups = {}
    for name, parameter in model.named_parameters():
        group = _parameter_group(name)
        entry = groups.setdefault(
            group,
            {"grad_l2_squared": 0.0, "tensors_with_grad": 0, "elements_with_grad": 0},
        )
        if parameter.grad is None:
            continue
        gradient = parameter.grad.detach().float()
        entry["grad_l2_squared"] += float(torch.sum(gradient * gradient).item())
        entry["tensors_with_grad"] += 1
        entry["elements_with_grad"] += int(gradient.numel())
    for values in groups.values():
        values["grad_l2_norm"] = float(np.sqrt(values.pop("grad_l2_squared")))
    return groups


def append_epoch_metrics(output_dir, record):
    path = os.path.join(output_dir, "06_epoch_metrics.jsonl")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    losses = record["losses"]
    print(
        "[debug][epoch {epoch}] total={total:.6f} CE={ce:.6f} "
        "shape={shape:.6f} weighted_shape={weighted:.6f} val_loss={val:.6f} "
        "val_acc={acc:.4f} RAG={rag}".format(
            epoch=record["epoch"],
            total=losses["train_total"],
            ce=losses["classification_ce"],
            shape=losses["shape_prototype"],
            weighted=losses["weighted_shape"],
            val=losses["validation_total"],
            acc=record["validation_accuracy"],
            rag="active" if record["rag_active"] else "inactive",
        )
    )
    for name, values in record.get("first_batch_gradients", {}).items():
        print(
            "  [grad] {}: L2={:.6g}, tensors={}, elements={}".format(
                name,
                values["grad_l2_norm"],
                values["tensors_with_grad"],
                values["elements_with_grad"],
            )
        )


def prepare_debug_dir(project_dir, debug_dir, dataset):
    if os.path.isabs(debug_dir):
        output_dir = debug_dir
    else:
        output_dir = os.path.join(project_dir, debug_dir)
    output_dir = os.path.join(output_dir, dataset)
    os.makedirs(output_dir, exist_ok=True)
    # JSONL is append-only during one run, so reset it when a new run starts.
    open(os.path.join(output_dir, "06_epoch_metrics.jsonl"), "w", encoding="utf-8").close()
    return output_dir


def save_pipeline_summary(
    output_dir,
    dataset,
    train_x,
    train_y,
    test_x,
    test_y,
    query_features,
    kb_path,
    config,
):
    kb_bytes = os.path.getsize(kb_path)
    kb_samples = kb_bytes // (512 * 4)
    summary = {
        "dataset": dataset,
        "train_shape": list(np.asarray(train_x).shape),
        "test_shape": list(np.asarray(test_x).shape),
        "train_labels": np.unique(np.asarray(train_y)).tolist(),
        "test_labels": np.unique(np.asarray(test_y)).tolist(),
        "query_feature_shapes": {
            name: list(_as_numpy(feature).shape)
            for name, feature in zip(FEATURE_NAMES, query_features)
        },
        "knowledge_base_path": os.path.abspath(kb_path),
        "knowledge_base_bytes": kb_bytes,
        "knowledge_base_shape": [kb_samples, 1, 512],
        "query_encoder": config.rag_type_backbone,
        "query_length": config.rag_length,
        "query_normalization": config.rag_datanorm,
        "tsfm_normalization": config.rag_tsfm_datanorm,
        "rag_metric": config.rag_metric,
        "rag_index_type": config.rag_type,
        "rag_neighbors": config.faiss_near_num,
        "rag_epoch": config.rag_epoch,
    }
    with open(os.path.join(output_dir, "00_pipeline_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("[debug] target train/test shapes:", summary["train_shape"], summary["test_shape"])
    print("[debug] query feature shapes:", summary["query_feature_shapes"])
    print("[debug] knowledge-base shape:", summary["knowledge_base_shape"])
    print("[debug] wrote pipeline summary to", output_dir)


def save_dataset_overview(train_x, train_y, output_dir, max_classes=6):
    train_x = np.asarray(train_x)
    train_y = np.asarray(train_y)
    classes = np.unique(train_y)[:max_classes]
    fig, axes = plt.subplots(len(classes), 1, figsize=(11, 2.2 * len(classes)), squeeze=False)

    for row, class_id in enumerate(classes):
        sample_idx = int(np.flatnonzero(train_y == class_id)[0])
        sample = _series(train_x[sample_idx])
        axes[row, 0].plot(np.arange(sample.size), sample, linewidth=1.4)
        axes[row, 0].set_title("class {} | train sample {} | length {}".format(class_id, sample_idx, sample.size))
        axes[row, 0].set_xlabel("time step")
        axes[row, 0].set_ylabel("value")
        axes[row, 0].grid(alpha=0.25)

    fig.suptitle("Target-dataset examples: one CBF series per class", y=1.01)
    fig.tight_layout()
    path = os.path.join(output_dir, "01_dataset_examples.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("[debug] wrote", path)


def save_query_feature_overview(query_features, output_dir, sample_index=0):
    vectors = [_series(feature[sample_index]) for feature in query_features]
    dimensions = [vector.size for vector in vectors]
    heatmap = np.stack([_standardize(_compress_vector(vector)) for vector in vectors])

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), gridspec_kw={"height_ratios": [1, 2]})
    axes[0].bar(FEATURE_NAMES, dimensions)
    axes[0].set_ylabel("feature dimensions")
    axes[0].set_title("Five query-feature groups before the learned 128-D projection")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].grid(axis="y", alpha=0.25)

    image = axes[1].imshow(heatmap, aspect="auto", cmap="coolwarm", vmin=-3, vmax=3)
    axes[1].set_yticks(np.arange(len(FEATURE_NAMES)), FEATURE_NAMES)
    axes[1].set_xlabel("feature position after mean-pooling to 128 display bins")
    axes[1].set_title("Standardized feature patterns for train sample {}".format(sample_index))
    fig.colorbar(image, ax=axes[1], label="standardized value")

    fig.tight_layout()
    path = os.path.join(output_dir, "02_query_features.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("[debug] wrote", path)


def save_training_curves(history, output_dir, rag_epoch):
    if not history["epoch"]:
        return
    epochs = np.asarray(history["epoch"])
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(epochs, history["train_loss"], label="train total")
    axes[0].plot(epochs, history["val_loss"], label="validation total")
    axes[0].plot(epochs, history["classification_ce"], label="classification CE")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history["shape_prototype"], label="shape prototype")
    axes[1].plot(epochs, history["weighted_shape"], label="shape_alpha x shape prototype")
    axes[1].set_ylabel("shape loss")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    axes[2].plot(epochs, history["val_accuracy"], label="validation accuracy")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("accuracy")
    axes[2].set_ylim(0.0, 1.02)
    axes[2].grid(alpha=0.25)

    for axis in axes:
        for event_epoch in history.get("rag_build_epochs", []):
            axis.axvline(event_epoch, color="tab:orange", linestyle="--", alpha=0.8)
        if rag_epoch > 0:
            axis.set_title("orange dashed line = FAISS index build")

    fig.tight_layout()
    path = os.path.join(output_dir, "03_training_curves.png")
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(output_dir, "03_training_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


@torch.no_grad()
def save_r2r_snapshot(
    model,
    dataset,
    rag_index,
    kb_path,
    output_dir,
    device,
    epoch,
    num_neighbors=5,
    sample_index=0,
    tag="index-built",
):
    """Save one end-to-end R2R trace, including full numeric feature arrays."""
    if rag_index is None:
        return

    batch_size = min(2, len(dataset))  # BatchNorm-safe in the full forward path.
    records = [dataset[(sample_index + offset) % len(dataset)] for offset in range(batch_size)]
    x_batch = torch.stack([record[0] for record in records]).to(device)
    labels = torch.stack([record[2] for record in records]).long().to(device)
    m_features = [
        torch.stack([record[1][feature_idx] for record in records]).to(device)
        for feature_idx in range(len(records[0][1]))
    ]

    was_training = model.training
    model.eval()
    query_embeddings = model(x_batch, labels=None, m_features=m_features, index_rag=None)
    query_np = query_embeddings[:1].detach().float().cpu().numpy().astype("float32")

    if rag_index.metric_type == "COSINE":
        import faiss

        faiss.normalize_L2(query_np)

    model_k = int(model.faiss_near_num)
    search_k = max(int(num_neighbors), model_k)
    distances, indices = rag_index.index.search(query_np, search_k)
    all_neighbor_ids = indices[0].astype(np.int64)
    used_neighbor_ids = all_neighbor_ids[:model_k]
    display_count = min(int(num_neighbors), search_k)
    display_neighbor_ids = all_neighbor_ids[:display_count]

    captured = {}
    attention_calls = []

    def fusion_hook(_module, inputs, output):
        captured["backbone"] = inputs[0].detach().float().cpu()
        captured["query"] = inputs[1].detach().float().cpu()
        if len(inputs) > 2 and inputs[2] is not None:
            captured["retrieved"] = inputs[2].detach().float().cpu()
        captured["fused"] = output.detach().float().cpu()

    def retrieval_hook(_module, inputs, output):
        captured["retrieval_raw"] = inputs[0].detach().float().cpu()
        captured["retrieval_projected"] = output.detach().float().cpu()

    def attention_hook(_module, _inputs, output):
        attention_calls.append(output.detach().float().cpu())

    handles = [
        model.tri_fusion.register_forward_hook(fusion_hook),
        model.rag_proj.register_forward_hook(retrieval_hook),
        model.attention_head.register_forward_hook(attention_hook),
    ]
    prototype_backup = model.class_proto_centers.detach().clone()
    try:
        logits, snapshot_loss = model(
            x_batch, labels=labels, m_features=m_features, index_rag=rag_index
        )
        prototype_centers_used = model.class_proto_centers.detach().float().cpu().clone()
    finally:
        model.class_proto_centers.data.copy_(prototype_backup)
        for handle in handles:
            handle.remove()
    if was_training:
        model.train()

    probabilities = torch.softmax(logits[0], dim=0).detach().float().cpu().numpy()
    predicted_class = int(probabilities.argmax())

    used_distances = distances[0, :model_k].astype(np.float32)
    neighbor_embeddings = np.asarray(rag_index.embeddings[used_neighbor_ids]).astype(
        np.float32, copy=True
    )
    if rag_index.metric_type in ("IP", "COSINE"):
        ot_costs = np.maximum(1.0 - used_distances, 0.0)
    else:
        ot_costs = used_distances.copy()
    normalized_costs = ot_costs / (0.1 + 1e-8)
    normalized_costs = normalized_costs - normalized_costs.min()
    ot_kernel = np.exp(-normalized_costs)
    ot_weights = ot_kernel / (ot_kernel.sum() + 1e-8)
    if np.isnan(ot_weights).any():
        ot_weights = np.ones_like(ot_weights) / model_k
    ot_centroid = np.sum(ot_weights[:, None] * neighbor_embeddings, axis=0)
    query_vector = query_embeddings[0].detach().float().cpu().numpy()
    query_minus_centroid = query_vector - ot_centroid
    retrieval_raw_reconstructed = np.concatenate([ot_centroid, query_minus_centroid])

    backbone = captured["backbone"][0]
    gate_m = torch.sigmoid(
        torch.nn.functional.linear(
            backbone,
            model.tri_fusion.gate_m[0].weight.detach().float().cpu(),
            model.tri_fusion.gate_m[0].bias.detach().float().cpu(),
        )
    )
    gate_r = torch.sigmoid(
        torch.nn.functional.linear(
            backbone,
            model.tri_fusion.gate_r[0].weight.detach().float().cpu(),
            model.tri_fusion.gate_r[0].bias.detach().float().cpu(),
        )
    )

    kb_samples = os.path.getsize(kb_path) // (512 * 4)
    kb = np.memmap(kb_path, dtype="float32", mode="r", shape=(kb_samples, 1, 512))
    display_neighbor_series = np.asarray(kb[display_neighbor_ids, 0]).copy()

    label_path = os.path.join(os.path.dirname(kb_path), "source_label.dat")
    neighbor_labels = None
    if os.path.isfile(label_path) and os.path.getsize(label_path) == kb_samples * 4:
        kb_labels = np.memmap(label_path, dtype="int32", mode="r", shape=(kb_samples,))
        neighbor_labels = np.asarray(kb_labels[all_neighbor_ids]).tolist()

    kb_dir = os.path.dirname(kb_path)
    dataset_id_path = None
    for candidate in ("source_dataset.dat", "source_dataset_id.dat"):
        candidate_path = os.path.join(kb_dir, candidate)
        if os.path.isfile(candidate_path) and os.path.getsize(candidate_path) == kb_samples * 4:
            dataset_id_path = candidate_path
            break
    neighbor_dataset_ids = None
    neighbor_dataset_names = None
    dataset_name_map = {}
    if dataset_id_path is not None:
        kb_dataset_ids = np.memmap(
            dataset_id_path, dtype="int32", mode="r", shape=(kb_samples,)
        )
        neighbor_dataset_ids = np.asarray(kb_dataset_ids[all_neighbor_ids]).tolist()
        map_path = os.path.join(kb_dir, "source_dataset_map.json")
        if os.path.isfile(map_path):
            with open(map_path, "r", encoding="utf-8") as stream:
                loaded_map = json.load(stream)
            dataset_name_map = {str(key): str(value) for key, value in loaded_map.items()}
            neighbor_dataset_names = [
                dataset_name_map.get(str(dataset_id), f"dataset_id_{dataset_id}")
                for dataset_id in neighbor_dataset_ids
            ]

    query_series = _series(x_batch[0])
    rows = 1 + display_count
    fig, axes = plt.subplots(rows, 1, figsize=(12, 2.0 * rows), squeeze=False)
    axes[0, 0].plot(np.linspace(0, 1, query_series.size), query_series, linewidth=1.6)
    axes[0, 0].set_title(
        "target query | true class {} | predicted class {} | length {}".format(
            int(labels[0]), predicted_class, query_series.size
        )
    )
    axes[0, 0].set_ylabel("value")
    axes[0, 0].grid(alpha=0.25)

    for rank, (kb_id, distance, series) in enumerate(
        zip(display_neighbor_ids, distances[0, :display_count], display_neighbor_series), start=1
    ):
        label_text = ""
        if neighbor_labels is not None:
            label_text = " | source class {}".format(neighbor_labels[rank - 1])
        axes[rank, 0].plot(np.linspace(0, 1, series.size), series, linewidth=1.2)
        axes[rank, 0].set_title(
            "neighbor #{} | KB id {}{} | FAISS value {:.6f}".format(
                rank, int(kb_id), label_text, float(distance)
            )
        )
        axes[rank, 0].set_ylabel("value")
        axes[rank, 0].grid(alpha=0.25)
    axes[-1, 0].set_xlabel("normalized time position")
    fig.suptitle("Actual R2R retrieval at epoch {}".format(epoch), y=1.005)
    fig.tight_layout()
    retrieval_path = os.path.join(output_dir, "04_retrieval_epoch_{:03d}.png".format(epoch))
    fig.savefig(retrieval_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    feature_names = [name for name in ("backbone", "query", "retrieved", "fused") if name in captured]
    fusion_matrix = np.stack([_series(captured[name][0]) for name in feature_names])
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), gridspec_kw={"height_ratios": [2, 1]})
    image = axes[0].imshow(fusion_matrix, aspect="auto", cmap="coolwarm")
    axes[0].set_yticks(np.arange(len(feature_names)), feature_names)
    axes[0].set_xlabel("feature dimension")
    axes[0].set_title("128-D representations entering and leaving tri-fusion")
    fig.colorbar(image, ax=axes[0], label="feature value")
    axes[1].bar(np.arange(probabilities.size), probabilities)
    axes[1].set_xticks(np.arange(probabilities.size))
    axes[1].set_xlabel("target class")
    axes[1].set_ylabel("predicted probability")
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fusion_path = os.path.join(output_dir, "05_fusion_epoch_{:03d}.png".format(epoch))
    fig.savefig(fusion_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

    snapshot = {
        "tag": tag,
        "epoch": int(epoch),
        "target_sample_index": int(sample_index),
        "target_true_class": int(labels[0].item()),
        "target_predicted_class": predicted_class,
        "snapshot_total_loss": float(snapshot_loss.item()),
        "class_probabilities": probabilities.tolist(),
        "neighbors_used_by_model": model_k,
        "neighbors_displayed": display_count,
        "neighbor_ids_used_by_model": used_neighbor_ids.tolist(),
        "neighbor_faiss_values_used_by_model": used_distances.astype(float).tolist(),
        "ot_costs": ot_costs.astype(float).tolist(),
        "ot_weights": ot_weights.astype(float).tolist(),
        "neighbor_source_labels": neighbor_labels,
        "neighbor_source_dataset_ids": neighbor_dataset_ids,
        "neighbor_source_dataset_names": neighbor_dataset_names,
        "knowledge_base_metadata": {
            "source_label_file": label_path if os.path.isfile(label_path) else None,
            "source_dataset_id_file": dataset_id_path,
            "source_dataset_map_available": bool(dataset_name_map),
            "dataset_name_note": (
                "Dataset names are unavailable because the released KB directory has no "
                "source_dataset.dat/source_dataset_map.json mapping."
                if dataset_id_path is None
                else None
            ),
        },
        "fusion_feature_shapes": {
            name: list(captured[name].shape) for name in feature_names
        },
    }
    json_path = os.path.join(output_dir, "04_retrieval_epoch_{:03d}.json".format(epoch))
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=2)
    arrays = {
        "target_series": query_series,
        "displayed_neighbor_series": display_neighbor_series,
        "query_feature_raw": _series(m_features[0][0]),
        "query_feature_downsample_x2": _series(m_features[1][0]),
        "query_feature_downsample_x4": _series(m_features[2][0]),
        "query_feature_shape_stats": _series(m_features[3][0]),
        "query_feature_gated": _series(m_features[4][0]),
        "query_projected_128d": query_vector,
        "neighbor_ids_used": used_neighbor_ids,
        "neighbor_faiss_values_used": used_distances,
        "neighbor_embeddings_128d": neighbor_embeddings,
        "ot_costs": ot_costs,
        "ot_weights": ot_weights,
        "ot_centroid_128d": ot_centroid,
        "query_minus_centroid_128d": query_minus_centroid,
        "retrieval_raw_256d_reconstructed": retrieval_raw_reconstructed,
        "retrieval_raw_256d_captured": _series(captured["retrieval_raw"][0]),
        "retrieval_projected_128d": _series(captured["retrieval_projected"][0]),
        "backbone_128d": _series(captured["backbone"][0]),
        "fusion_query_128d": _series(captured["query"][0]),
        "fusion_retrieved_128d": _series(captured["retrieved"][0]),
        "query_gate_128d": _series(gate_m),
        "retrieval_gate_128d": _series(gate_r),
        "fused_128d": _series(captured["fused"][0]),
        "attention_initial": _series(attention_calls[0][0]),
        "attention_shape_tokens": _series(attention_calls[1][0]),
        "class_logits": _series(logits[0]),
        "class_probabilities": probabilities,
        "class_prototype_centers": _as_numpy(prototype_centers_used),
    }
    npz_path = os.path.join(output_dir, "07_feature_vectors_epoch_{:03d}.npz".format(epoch))
    np.savez_compressed(npz_path, **arrays)

    vector_summary = {
        "epoch": int(epoch),
        "note": "Full arrays are in the matching NPZ; first_values is only a short preview.",
        "vectors": {name: _vector_summary(value) for name, value in arrays.items()},
    }
    summary_path = os.path.join(
        output_dir, "07_feature_vector_summary_epoch_{:03d}.json".format(epoch)
    )
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(vector_summary, f, ensure_ascii=False, indent=2)

    print("[debug] target true/predicted class:", int(labels[0].item()), predicted_class)
    print("[debug] retrieved KB ids used by model:", used_neighbor_ids.tolist())
    print("[debug] OT weights:", ot_weights.astype(float).tolist())
    for name in ("query_projected_128d", "retrieval_projected_128d", "fused_128d"):
        print("[debug] {} summary: {}".format(name, _vector_summary(arrays[name])))
    print("[debug] wrote", retrieval_path)
    print("[debug] wrote", fusion_path)
    print("[debug] wrote full vectors to", npz_path)
