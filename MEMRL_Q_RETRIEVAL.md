# MemRL-inspired Q retrieval prototype

This optional prototype adapts MemRL (arXiv:2601.03192v2, sections 4.1-4.3)
to R2R's numerical-instance retrieval. It is not a reproduction of its LLM-agent
experiments and has not been benchmarked on HAR/UCR. The existing command-line
drivers stay unchanged: without attaching `index_raw.q_memory`, R2R follows its
original retrieval path. Utilities never update implicitly inside model.forward.

## What is connected

- `models/unishapemodel_r2r.py:rag_scheme_ot` detects an attached `UtilityMemory`.
- Shared UniShape and multivariate/HAR retrieval use similarity recall, an optional
  cosine threshold, and z-normalized similarity/Q reranking. Aggregation of the
  selected neighbors still uses the original R2R similarity kernel.
- Candidates with FAISS ID -1 are ignored. If no candidates pass, the retrieval
  contribution is zero, including after the projection bias. The query branch
  remains active. This fallback is not, by itself, unknown-class rejection.
- `DelayedUtilityFeedback` records prediction-time logits and stable retrieved
  IDs, then updates utilities only when the caller explicitly supplies labels.
- The Mantis and nested `R2R/` checkout are not modified.

## Minimal attachment

```python
import numpy as np
from utils.retrieval_utility import UtilityMemory, DelayedUtilityFeedback

# build_index(...) is the existing FAISS builder. Keep one inference checkpoint
# and one index/projection version fixed during the initial utility experiment.
index_raw = build_index(...)
index_raw.q_memory = UtilityMemory(
    np.arange(len(index_raw.embeddings)),
    version="checkpoint-a/index-a",
    candidate_k=80,  # recall pool; final k is still args.faiss_near_num
    q_weight=0.5,
    alpha=0.3,
    min_similarity=None,  # calibrate on permitted past/calibration data if used
)
feedback = DelayedUtilityFeedback(index_raw.q_memory, max_pending=10000)
```

MemRL uses memory-local scalars Q_i, not a DQN. Here Q starts at zero and learns
clipped relative classification gain, so it can be negative and is not a success
probability. Its alpha/lambda defaults are illustrative paper values, not tuned
HAR settings. With all Q values zero, selection reduces to similarity retrieval.

## Prediction and delayed feedback

For **UniShapeMVR2R**, `labels=None` together with `m_features` invokes its
knowledge-base embedding path, not classification. For a prediction-only call,
temporarily use dummy labels with `model.eval()` and `torch.no_grad()`, and
discard the returned supervised loss; the MV implementation does not update
class prototypes in eval mode. The actual target must not affect prediction.
For the univariate implementation this is insufficient: it updates prototypes
even in eval mode, so preserve/restore prototypes (as the continual driver does)
or refactor inference before using it in a delayed-label stream.

```python
# Example for the MV/HAR implementation only. The model and index are frozen.
model.eval()
with torch.no_grad():
    dummy = torch.zeros(len(x), dtype=torch.long, device=x.device)
    fused_logits, _ = model(x, dummy, query_features, index_raw)
    trace = index_raw.q_memory.last_trace  # snapshot before another retrieval
    # Same checkpoint, query branch, fusion and classification head; remove only
    # external retrieval. This is not a separately trained TSFM-only baseline.
    base_logits, _ = model(x, dummy, query_features, None)

feedback.record(
    sample_ids, trace,
    base_logits.cpu().numpy(), fused_logits.cpu().numpy(),
)
# At a later step, only for samples whose authorized labels have arrived:
rewards = feedback.observe(arrived_sample_ids, arrived_labels)
```

Reward = clip((CE(no retrieval, y) - CE(with retrieval, y))/reward_clip, -1, 1).
All selected memories receive the same group reward; repeated IDs in a feedback
batch are averaged before an EMA update. This is approximate credit assignment,
not an individual causal effect. Start with k=1 to study credit more cleanly, and
compare against k=20 shared rewards. Do not use classifier confidence as ground
truth feedback.

## Versions, evaluation, and open-world limits

1. Never call `observe` with held-out validation/test labels in a fixed evaluation.
   To evaluate online feedback, define a distinct feedback stream, predict before
   updating, and report that protocol explicitly. Do not repeatedly adapt on the
   same held-out test set while calling it ordinary test accuracy.
2. Utilities are not part of the model state_dict. Save/restore
   `index_raw.q_memory.state_dict()` alongside the corresponding model/index
   checkpoint. IDs must refer to persistent source instances, not arbitrary new
   index positions. The initial arange convention is valid only for fixed source
   ordering and an unchanged source pool.
3. Updating the TSFM/fusion changes expected rewards; changing m_projection also
   changes the retrieval space. Assign a new version and reset or recalibrate Q.
   Stale feedback is rejected; version strings are caller-managed, not automatic
   checkpoint fingerprints. A version mismatch cannot itself solve stale feedback.
4. The code does not insert new instances, expand a class head, cluster unknown
   classes, or implement an open-set reward. A returned label outside the original
   prediction-time head is rejected rather than assigned an invalid CE reward.
5. A global Q_i averages across queries and domains. Context-conditional values,
   exploration, evidence counts/confidence, class-balanced retention and utility
   drift are further research, not provided guarantees.
6. Avoid judging a memory on itself or overlapping time windows. Distinguish the
   value of using an existing memory from the value of adding a new memory.
7. MemRL's stationary/frozen-policy assumptions do not establish a no-forgetting
   guarantee for changing time-series domains, new classes or trainable TSFMs.

## Validation

```text
python -m unittest discover -s tests -p test_retrieval_utility.py -v
```

CPU tests cover the real shared retrieval hook with an exact search substitute,
default aggregation, cold start, utility reranking, missing FAISS candidates,
fallback masking, delayed historical rewards, duplicate feedback, new-class
labels, and stale versions. Full neural/FAISS/GPU accuracy experiments require the
project environment, datasets and checkpoints.
