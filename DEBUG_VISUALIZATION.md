# R2R visual walkthrough

The normal training path is unchanged. The diagnostics in this document are
enabled only when `--debug_visualize` is passed to
`main_r2r_finetune_unishape.py`.

## Three-epoch educational run

Run from the repository root:

```bash
python -u main_r2r_finetune_unishape.py \
  --dataset CBF \
  --dataroot ./UCRArchive_2018 \
  --source_dir . \
  --save_path r2r_unishape_cbf_visual_debug.csv \
  --cuda cuda:0 \
  --ensemble_num_model 1 \
  --epoch 3 \
  --debug_visualize \
  --debug_rag_epoch 2 \
  --debug_every 1 \
  --debug_neighbors 5
```

`--debug_rag_epoch 2` deliberately changes CBF's paper setting from 200 to 2
so the FAISS path is visible in a short run. This command is for understanding
and smoke testing only. Do not report its accuracy as a reproduction result.

The run writes the following files under `debug_outputs/CBF/`:

- `00_pipeline_summary.json`: exact dataset, feature, knowledge-base and RAG settings.
- `00_loss_guide.json`: the total-loss formula, every loss term's meaning, and why there is no separate retrieval loss.
- `00_model_parameters.json`: every parameter's name, shape, trainability and module group, plus group totals.
- `01_dataset_examples.png`: one raw CBF series from each target class.
- `02_query_features.png`: the five Rocket/shape feature groups before projection.
- `03_training_curves.png`: total/CE/shape losses and accuracy, with the FAISS build epoch marked.
- `03_training_history.json`: numeric values used in the training plot.
- `04_retrieval_epoch_001.png`: the target query and actual retrieved KB series.
- `04_retrieval_epoch_001.json`: neighbor IDs, FAISS values, OT costs/weights and predictions.
- `05_fusion_epoch_001.png`: backbone, query, retrieved and fused 128-D features.
- `06_epoch_metrics.jsonl`: one readable record per epoch, including split losses, RAG state and first-batch gradient norms by module.
- `07_feature_vectors_epoch_001.npz`: full numeric arrays for query features, neighbors, OT, gates, attention, fusion, logits and class prototypes.
- `07_feature_vector_summary_epoch_001.json`: shapes/statistics and the first eight values of those arrays.

The terminal deliberately prints summaries rather than thousands of feature
values. The complete values are preserved in the NPZ file. Inspect them with:

```bash
python - <<'PY'
import numpy as np

p = "debug_outputs/CBF/07_feature_vectors_epoch_001.npz"
z = np.load(p)
print(z.files)
for key in z.files:
    print(key, z[key].shape, z[key].dtype)
print("fused vector:", z["fused_128d"])
PY
```

The loss log uses these meanings:

- `classification_ce`: target-class cross entropy with the configured label smoothing.
- `shape_prototype`: high-attention shape tokens are encouraged to match their learned class prototype.
- `weighted_shape`: `shape_alpha * shape_prototype`; this is the amount added to CE.
- `train_total`: the loss passed to `backward()` and optimized.

There is no standalone retrieval loss. FAISS search is non-differentiable and
uses a detached query; the retrieval projection and tri-fusion parameters learn
indirectly from the downstream classification and shape-prototype objectives.

## Paper-compatible run

Omit all debug-only overrides for reported experiments:

```bash
python -u main_r2r_finetune_unishape.py \
  --dataset CBF \
  --dataroot ./UCRArchive_2018 \
  --source_dir . \
  --save_path r2r_unishape_cbf_official.csv \
  --cuda cuda:0 \
  --ensemble_num_model 5 \
  --epoch 300
```

The official CBF configuration constructs the R2R index at epoch 199 (the
200th epoch). Debug plots are optional and do not alter the schedule unless
`--debug_rag_epoch` is explicitly supplied.
