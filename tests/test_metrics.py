import unittest

from rag_eval.metrics import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from rag_eval.text import char_f1, exact_match


class MetricsTest(unittest.TestCase):
    def test_hit_recall_mrr(self):
        relevant = ["d1", "d2"]
        retrieved = ["d3", "d2", "d1"]
        self.assertEqual(hit_at_k(relevant, retrieved, 3), 1.0)
        self.assertEqual(recall_at_k(relevant, retrieved, 3), 1.0)
        self.assertAlmostEqual(reciprocal_rank(relevant, retrieved), 0.5)
        self.assertAlmostEqual(precision_at_k(relevant, retrieved, 3), 2 / 3)

    def test_hit_miss(self):
        self.assertEqual(hit_at_k(["d1"], ["d2", "d3"], 2), 0.0)
        self.assertEqual(recall_at_k(["d1"], ["d2", "d3"], 2), 0.0)
        self.assertEqual(reciprocal_rank(["d1"], ["d2", "d3"]), 0.0)

    def test_ndcg(self):
        relevant = ["d1", "d2"]
        retrieved = ["d2", "d3", "d1"]
        self.assertAlmostEqual(ndcg_at_k(relevant, retrieved, 3), 1.5 / (1 + 1 / 1.5849625), places=5)

    def test_answer_text_metrics(self):
        self.assertEqual(char_f1("检索增强生成", "检索增强生成"), 1.0)
        self.assertEqual(char_f1("完全无关", "检索增强生成"), 0.0)
        self.assertEqual(exact_match("RAG 是什么？", "rag 是什么"), 1.0)


if __name__ == "__main__":
    unittest.main()
