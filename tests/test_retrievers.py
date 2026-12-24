import unittest

from rag_eval.retrievers import BM25Retriever, TfidfRetriever

DOCUMENTS = [
    {"doc_id": "d1", "title": "RAG 检索", "text": "RAG 先检索文档，再基于证据生成答案。"},
    {"doc_id": "d2", "title": "向量数据库", "text": "向量数据库用于存储向量并做近似最近邻搜索。"},
    {"doc_id": "d3", "title": "文档切分", "text": "文档切分需要设置 chunk size 和 overlap。"},
]


class RetrieverTest(unittest.TestCase):
    def test_tfidf_returns_expected_doc(self):
        retriever = TfidfRetriever(DOCUMENTS)
        results = retriever.retrieve("RAG 检索 文档", k=2)
        self.assertEqual(results[0]["doc_id"], "d1")
        self.assertEqual(len(results), 2)

    def test_bm25_returns_expected_doc(self):
        retriever = BM25Retriever(DOCUMENTS)
        results = retriever.retrieve("RAG 检索 文档", k=2)
        self.assertEqual(results[0]["doc_id"], "d1")

    def test_top_k_limit(self):
        retriever = TfidfRetriever(DOCUMENTS)
        self.assertEqual(len(retriever.retrieve("文档", k=1)), 1)


if __name__ == "__main__":
    unittest.main()
