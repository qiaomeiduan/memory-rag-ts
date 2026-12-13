"""Optional MemRL-inspired utility reranking and explicit delayed feedback.

No labels enter retrieval. Utilities change only through update()/observe().
The reward is retrieval gain, not MemRL's absolute task-success reward. A single
scalar per memory is a baseline: context dependence and multi-item credit remain
research questions. Keep the inference model fixed within a version.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RetrievalTrace:
    memory_ids: np.ndarray  # [batch, k], -1 marks padding
    weights: np.ndarray
    version: str

    @property
    def has_neighbors(self):
        return (self.memory_ids >= 0).any(axis=1)


class UtilityMemory:
    """Sidecar for a RAGIndex; IDs must survive index reconstruction unchanged."""

    def __init__(
        self, memory_ids, *, version, candidate_k=80, q_weight=0.5,
        alpha=0.3, min_similarity=None,
    ):
        ids = np.asarray(memory_ids, dtype=np.int64)
        if ids.ndim != 1 or len(ids) == 0 or (ids < 0).any():
            raise ValueError("memory_ids must be a nonempty vector of nonnegative IDs")
        if len(np.unique(ids)) != len(ids):
            raise ValueError("memory IDs must be unique")
        if not version or candidate_k < 1 or not 0 <= q_weight <= 1 or not 0 < alpha <= 1:
            raise ValueError("invalid version, candidate_k, q_weight, or alpha")
        if min_similarity is not None and not np.isfinite(min_similarity):
            raise ValueError("min_similarity must be finite")
        self.memory_ids = ids.copy()
        self.version = str(version)
        self.candidate_k = int(candidate_k)
        self.q_weight = float(q_weight)
        self.alpha = float(alpha)
        self.min_similarity = min_similarity
        self.q = np.zeros(len(ids), dtype=np.float64)
        self.counts = np.zeros(len(ids), dtype=np.int64)
        self._rows = {int(mid): row for row, mid in enumerate(ids)}
        self.last_trace = None

    def update(self, trace, rewards):
        """EMA of observed gains; shared reward is approximate group attribution.

        Multiple occurrences of an ID in one feedback batch are averaged before
        one EMA step, avoiding arbitrary batch-order effects.
        """
        if trace.version != self.version:
            raise ValueError("stale model/index version; archive or recalibrate old utilities")
        rewards = np.asarray(rewards, dtype=np.float64)
        if rewards.shape != (len(trace.memory_ids),) or not np.isfinite(rewards).all():
            raise ValueError("one finite reward is required per trace row")
        if (np.abs(rewards) > 1).any():
            raise ValueError("rewards must be in [-1, 1]")
        updates = {}
        for ids, reward in zip(trace.memory_ids, rewards):
            for mid in np.unique(ids[ids >= 0]):
                if int(mid) not in self._rows:
                    raise ValueError("trace references an unknown memory ID")
                updates.setdefault(self._rows[int(mid)], []).append(float(reward))
        for row, values in updates.items():
            self.q[row] += self.alpha * (np.mean(values) - self.q[row])
            self.counts[row] += len(values)

    def state_dict(self):
        return {
            "memory_ids": self.memory_ids.copy(), "version": self.version,
            "q": self.q.copy(), "counts": self.counts.copy(),
        }

    def load_state_dict(self, state):
        if state["version"] != self.version or not np.array_equal(state["memory_ids"], self.memory_ids):
            raise ValueError("utility checkpoint belongs to different IDs or model/index version")
        q = np.asarray(state["q"], dtype=np.float64)
        counts = np.asarray(state["counts"], dtype=np.int64)
        if q.shape != self.q.shape or counts.shape != self.counts.shape:
            raise ValueError("utility checkpoint shape mismatch")
        if not np.isfinite(q).all() or (np.abs(q) > 1).any() or (counts < 0).any():
            raise ValueError("invalid utility checkpoint")
        self.q[:] = q
        self.counts[:] = counts


def _zscore(values):
    return (values - values.mean()) / max(float(values.std()), 1e-8)


def retrieve_with_utility(query, rag_index, k, eps):
    """Recall -> relevance filter -> utility rerank -> original R2R aggregation."""
    import torch

    memory = rag_index.q_memory
    embeddings = rag_index.embeddings
    if len(embeddings) != len(memory.memory_ids):
        raise ValueError("attach a matching UtilityMemory after rebuilding/changing the index")
    if k < 1 or eps <= 0 or not np.isfinite(eps):
        raise ValueError("k and eps must be positive")
    metric = rag_index.metric_type
    if metric not in ("COSINE", "IP", "L2"):
        raise ValueError("unsupported retrieval metric")
    if memory.min_similarity is not None and metric != "COSINE":
        raise ValueError("min_similarity is a cosine threshold, not an IP/L2 threshold")
    query_np = query.detach().float().cpu().numpy().copy()
    if not np.isfinite(query_np).all():
        raise ValueError("query must be finite")
    if metric == "COSINE":
        query_np /= np.maximum(np.linalg.norm(query_np, axis=1, keepdims=True), 1e-12)
    recall_k = min(max(k, memory.candidate_k), len(embeddings))
    distances, indices = rag_index.index.search(query_np, recall_k)
    batch = len(query_np)
    selected_ids = np.full((batch, k), -1, dtype=np.int64)
    selected_weights = np.zeros((batch, k), dtype=np.float32)
    centroids = np.zeros((batch, embeddings.shape[1]), dtype=np.float32)
    for b in range(batch):
        rows = indices[b]
        # FAISS may return -1 when an IVF query has insufficient candidates.
        valid = (rows >= 0) & (rows < len(embeddings)) & np.isfinite(distances[b])
        rows = rows[valid]
        dists = distances[b][valid]
        similarity = -dists if metric == "L2" else dists
        if memory.min_similarity is not None:
            valid = similarity > memory.min_similarity
            rows, dists, similarity = rows[valid], dists[valid], similarity[valid]
        if not len(rows):
            continue
        scores = ((1 - memory.q_weight) * _zscore(similarity)
                  + memory.q_weight * _zscore(memory.q[rows]))
        chosen = np.argsort(-scores, kind="stable")[:k]
        rows, dists = rows[chosen], dists[chosen]
        # Change selection only; preserve R2R's similarity-based aggregation.
        costs = dists if metric == "L2" else np.maximum(1.0 - dists, 0.0)
        logits = -(costs - costs.min()) / eps
        weights = np.exp(logits)
        weights /= weights.sum()
        centroids[b] = weights @ embeddings[rows]
        selected_ids[b, :len(rows)] = memory.memory_ids[rows]
        selected_weights[b, :len(rows)] = weights
    memory.last_trace = RetrievalTrace(selected_ids, selected_weights, memory.version)
    center = torch.from_numpy(centroids).to(device=query.device, dtype=query.dtype)
    feature = torch.cat((center, query - center), dim=1)
    return mask_empty_retrieval(rag_index, feature)


def mask_empty_retrieval(rag_index, projected):
    """Mask after rag_proj too: its bias must not create fake retrieval evidence."""
    memory = getattr(rag_index, "q_memory", None)
    if memory is None:
        return projected
    if memory.last_trace is None or len(memory.last_trace.memory_ids) != len(projected):
        raise ValueError("missing or mismatched retrieval trace")
    mask = projected.new_tensor(memory.last_trace.has_neighbors).unsqueeze(-1)
    return projected * mask


def _log_probs(logits):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or not np.isfinite(logits).all() or logits.shape[1] < 1:
        raise ValueError("expected finite [batch, classes] logits")
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


class DelayedUtilityFeedback:
    """Store prediction-time evidence; supply labels explicitly only on arrival.

    Evaluations must not call observe(). This class does not decide which labels
    are authorized: the experiment driver must separate feedback and held-out
    evaluation streams. A full open-world protocol still needs unknown rejection,
    class-head expansion and trusted/pending memory management.
    """

    def __init__(self, memory, max_pending=10000, reward_clip=1.0):
        if max_pending < 1 or reward_clip <= 0 or not np.isfinite(reward_clip):
            raise ValueError("max_pending and reward_clip must be positive")
        self.memory = memory
        self.max_pending = max_pending
        self.reward_clip = float(reward_clip)
        self.pending = {}

    def record(self, sample_ids, trace, base_logits, fused_logits):
        """Use eval mode, one fixed model, and the same classifier for both paths."""
        sample_ids = list(sample_ids)
        base, fused = _log_probs(base_logits), _log_probs(fused_logits)
        if trace.version != self.memory.version:
            raise ValueError("stale model/index version")
        if base.shape != fused.shape or len(sample_ids) != len(base) or len(base) != len(trace.memory_ids):
            raise ValueError("batch or label-space mismatch")
        if len(set(sample_ids)) != len(sample_ids) or any(s in self.pending for s in sample_ids):
            raise ValueError("sample IDs must be unique, including pending predictions")
        if len(self.pending) + len(sample_ids) > self.max_pending:
            raise ValueError("pending capacity exceeded; use an explicit retention policy")
        for b, sid in enumerate(sample_ids):
            self.pending[sid] = (trace.memory_ids[b].copy(), trace.version, base[b].copy(), fused[b].copy())

    def observe(self, sample_ids, labels):
        sample_ids, labels = list(sample_ids), list(labels)
        if len(sample_ids) != len(labels) or len(set(sample_ids)) != len(sample_ids):
            raise ValueError("one label is required per distinct sample ID")
        events, rewards = [], []
        # Validate the whole batch before modifying Q or removing pending events.
        for sid, y in zip(sample_ids, labels):
            ids, version, base, fused = self.pending[sid]
            if version != self.memory.version:
                raise ValueError("stale model/index version; do not mix old and current utilities")
            if not isinstance(y, (int, np.integer)) or y < 0 or y >= len(base):
                raise ValueError("label was outside the prediction-time class head; use an open-set reward")
            # CE(base, y) - CE(fused, y), normalized/clipped to [-1, 1].
            reward = float(np.clip((fused[y] - base[y]) / self.reward_clip, -1.0, 1.0))
            events.append(ids)
            rewards.append(reward)
        if events:
            width = max(len(ids) for ids in events)
            ids_batch = np.full((len(events), width), -1, dtype=np.int64)
            for b, ids in enumerate(events):
                ids_batch[b, :len(ids)] = ids
            trace = RetrievalTrace(ids_batch, np.zeros_like(ids_batch, dtype=float), self.memory.version)
            self.memory.update(trace, rewards)
            for sid in sample_ids:
                del self.pending[sid]
        return np.asarray(rewards, dtype=np.float64)
