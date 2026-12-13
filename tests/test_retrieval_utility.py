"""CPU checks for optional utility retrieval, including the actual R2R hook.

Run: python -m unittest discover -s tests -p test_retrieval_utility.py -v
FAISS is replaced only at the search boundary by exact NumPy search. The actual
rag_scheme_ot function is loaded by AST to avoid importing GPU/model dependencies.
"""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from utils.retrieval_utility import (
    DelayedUtilityFeedback, RetrievalTrace, UtilityMemory,
    mask_empty_retrieval, retrieve_with_utility,
)


class ExactIndex:
    def __init__(self, embeddings, invalid=False):
        self.embeddings = embeddings
        self.invalid = invalid

    def search(self, queries, k):
        if self.invalid:
            return np.full((len(queries), k), -np.inf, dtype=np.float32), np.full((len(queries), k), -1, dtype=np.int64)
        scores = queries @ self.embeddings.T
        rows = np.argsort(-scores, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(scores, rows, axis=1), rows


def load_rag_hook():
    path = Path(__file__).resolve().parents[1] / "models" / "unishapemodel_r2r.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    function = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "rag_scheme_ot")

    def normalize_l2(x):
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    scope = {
        "np": np, "torch": torch,
        "faiss": SimpleNamespace(normalize_L2=normalize_l2),
        "retrieve_with_utility": retrieve_with_utility,
    }
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    return scope["rag_scheme_ot"]


class RetrievalUtilityTests(unittest.TestCase):
    def setUp(self):
        self.embeddings = np.array([[1., 0.], [.8, .6], [-1., 0.]], dtype=np.float32)
        self.index = SimpleNamespace(
            embeddings=self.embeddings, index=ExactIndex(self.embeddings), metric_type="COSINE",
        )
        self.memory = UtilityMemory([10, 20, 30], version="checkpoint-a/index-a", candidate_k=3)
        self.query = torch.tensor([[1., 0.]])
        self.hook = load_rag_hook()

    def attach(self):
        self.index.q_memory = self.memory

    def test_disabled_hook_preserves_original_aggregation(self):
        feature = self.hook(self.query, self.index, k=2)
        w = torch.softmax(torch.tensor([0., -2.]), dim=0)
        center = w @ torch.tensor(self.embeddings[:2])
        torch.testing.assert_close(feature, torch.cat((center, self.query[0] - center)).unsqueeze(0))

    def test_cold_start_matches_similarity_and_does_not_learn(self):
        expected = self.hook(self.query, self.index, k=2)
        self.attach()
        actual = self.hook(self.query, self.index, k=2)
        torch.testing.assert_close(actual, expected)
        np.testing.assert_array_equal(self.memory.last_trace.memory_ids, [[10, 20]])
        np.testing.assert_array_equal(self.memory.counts, [0, 0, 0])

    def test_feedback_changes_selection_but_threshold_filters_unrelated_memory(self):
        self.attach()
        self.memory.q_weight = 1.0
        self.memory.min_similarity = 0.5
        trace = RetrievalTrace(np.array([[20], [30]]), np.ones((2, 1)), self.memory.version)
        self.memory.update(trace, [.7, 1.0])
        self.hook(self.query, self.index, k=1)
        np.testing.assert_array_equal(self.memory.last_trace.memory_ids, [[20]])

    def test_empty_candidates_and_projection_bias_are_masked(self):
        self.attach()
        self.memory.min_similarity = 1.0
        feature = self.hook(self.query, self.index, k=2)
        torch.testing.assert_close(feature, torch.zeros_like(feature))
        projected = mask_empty_retrieval(self.index, torch.full((1, 2), 7.0))
        torch.testing.assert_close(projected, torch.zeros_like(projected))

    def test_faiss_minus_one_never_indexes_last_memory(self):
        self.attach()
        self.index.index = ExactIndex(self.embeddings, invalid=True)
        self.hook(self.query, self.index, k=4)
        np.testing.assert_array_equal(self.memory.last_trace.memory_ids, [[-1] * 4])
        self.assertFalse(self.memory.last_trace.has_neighbors.any())

    def test_delayed_reward_uses_prediction_time_logits_once(self):
        self.attach()
        self.hook(self.query, self.index, k=1)
        queue = DelayedUtilityFeedback(self.memory)
        base = np.array([[0., 0.]])
        fused = np.array([[2., 0.]])
        queue.record(["sample-a"], self.memory.last_trace, base, fused)
        np.testing.assert_array_equal(self.memory.q, [0., 0., 0.])
        # Later predictions or in-place caller modifications must not alter history.
        fused[:] = [[-10., 10.]]
        reward = queue.observe(["sample-a"], [0])[0]
        expected = np.log(1 / (1 + np.exp(-2))) - np.log(.5)
        self.assertAlmostEqual(reward, expected)
        self.assertAlmostEqual(self.memory.q[0], .3 * expected)
        self.assertEqual(self.memory.counts[0], 1)
        with self.assertRaises(KeyError):
            queue.observe(["sample-a"], [0])

    def test_negative_gain_penalizes_memory(self):
        self.attach()
        self.hook(self.query, self.index, k=1)
        queue = DelayedUtilityFeedback(self.memory)
        queue.record([1], self.memory.last_trace, [[2., 0.]], [[0., 2.]])
        self.assertEqual(queue.observe([1], [0])[0], -1.)
        self.assertAlmostEqual(self.memory.q[0], -.3)

    def test_true_novel_label_is_not_silently_scored_as_known(self):
        self.attach()
        self.hook(self.query, self.index, k=1)
        queue = DelayedUtilityFeedback(self.memory)
        queue.record([1], self.memory.last_trace, [[0., 0.]], [[0., 0.]])
        with self.assertRaisesRegex(ValueError, "class head"):
            queue.observe([1], [2])
        self.assertIn(1, queue.pending)
        np.testing.assert_array_equal(self.memory.counts, [0, 0, 0])

    def test_stale_feedback_and_reordered_checkpoints_are_rejected(self):
        self.attach()
        self.hook(self.query, self.index, k=1)
        queue = DelayedUtilityFeedback(self.memory)
        queue.record([1], self.memory.last_trace, [[0., 0.]], [[0., 0.]])
        self.memory.version = "checkpoint-b/index-b"
        with self.assertRaisesRegex(ValueError, "stale"):
            queue.observe([1], [0])
        other = UtilityMemory([30, 20, 10], version=self.memory.version)
        with self.assertRaises(ValueError):
            other.load_state_dict(self.memory.state_dict())

    def test_duplicate_memory_rewards_are_batch_order_invariant(self):
        trace = RetrievalTrace(np.array([[10], [10]]), np.ones((2, 1)), self.memory.version)
        self.memory.update(trace, [1., -1.])
        self.assertEqual(self.memory.q[0], 0.)
        self.assertEqual(self.memory.counts[0], 2)
        other = UtilityMemory([10, 20, 30], version=self.memory.version)
        other.load_state_dict(self.memory.state_dict())
        np.testing.assert_array_equal(other.counts, self.memory.counts)

    def test_mixed_batch_empty_row_falls_back_without_affecting_valid_row(self):
        self.attach()
        self.memory.min_similarity = .9
        queries = torch.tensor([[1., 0.], [0., 1.]])
        feature = self.hook(queries, self.index, k=2)
        torch.testing.assert_close(feature[0], torch.tensor([1., 0., 0., 0.]))
        torch.testing.assert_close(feature[1], torch.zeros(4))
        np.testing.assert_array_equal(self.memory.last_trace.has_neighbors, [True, False])
        projected = mask_empty_retrieval(self.index, torch.ones(2, 3))
        torch.testing.assert_close(projected[0], torch.ones(3))
        torch.testing.assert_close(projected[1], torch.zeros(3))


if __name__ == "__main__":
    unittest.main()
