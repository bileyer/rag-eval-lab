import math
from collections import Counter
from typing import Any, Dict, List

import numpy as np

from .text import tokenize


def _document_text(document: Dict[str, Any]) -> str:
    return f"{document.get('title', '')} {document.get('text', '')}"


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, documents: List[Dict[str, Any]]):
        self.documents = documents
        self.term_frequencies = [
            Counter(tokenize(_document_text(document))) for document in documents
        ]

        document_frequency: Counter = Counter()
        for frequencies in self.term_frequencies:
            document_frequency.update(frequencies.keys())

        count = len(documents)
        self.idf = {
            token: math.log((count + 1) / (frequency + 1)) + 1.0
            for token, frequency in document_frequency.items()
        }
        self.vectors = [self._vectorize(frequencies) for frequencies in self.term_frequencies]

    def _vectorize(self, frequencies: Counter) -> Dict[str, float]:
        vector = {
            token: frequency * self.idf.get(token, 0.0)
            for token, frequency in frequencies.items()
        }
        norm = math.sqrt(sum(value * value for value in vector.values()))
        if norm > 0:
            vector = {token: value / norm for token, value in vector.items()}
        return vector

    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        query_vector = self._vectorize(Counter(tokenize(query)))
        scores = [
            sum(query_value * vector.get(token, 0.0) for token, query_value in query_vector.items())
            for vector in self.vectors
        ]
        order = np.argsort(-np.asarray(scores))[:k]
        return [
            {
                "doc_id": self.documents[index]["doc_id"],
                "title": self.documents[index].get("title", ""),
                "text": self.documents[index].get("text", ""),
                "score": float(scores[index]),
            }
            for index in order
        ]


class BM25Retriever:
    """Small Okapi BM25 implementation with character-bigram tokenization."""

    name = "bm25"

    def __init__(self, documents: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(_document_text(document)) for document in documents]
        self.term_frequencies = [Counter(tokens) for tokens in self.tokens]
        self.doc_lengths = [len(tokens) for tokens in self.tokens]
        self.avg_length = sum(self.doc_lengths) / max(1, len(self.doc_lengths))

        document_frequency: Counter = Counter()
        for tokens in self.tokens:
            document_frequency.update(set(tokens))

        count = len(documents)
        self.idf = {
            token: math.log(1 + (count - frequency + 0.5) / (frequency + 0.5))
            for token, frequency in document_frequency.items()
        }

    def retrieve(self, query: str, k: int = 3) -> List[Dict[str, Any]]:
        query_tokens = tokenize(query)
        scores = []
        for index, frequencies in enumerate(self.term_frequencies):
            length = self.doc_lengths[index]
            score = 0.0
            for token in query_tokens:
                frequency = frequencies.get(token, 0)
                if frequency == 0:
                    continue
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / max(1.0, self.avg_length)
                )
                score += self.idf.get(token, 0.0) * frequency * (self.k1 + 1) / denominator
            scores.append(score)

        order = np.argsort(-np.asarray(scores))[:k]
        return [
            {
                "doc_id": self.documents[index]["doc_id"],
                "title": self.documents[index].get("title", ""),
                "text": self.documents[index].get("text", ""),
                "score": float(scores[index]),
            }
            for index in order
        ]


def build_retriever(name: str, documents: List[Dict[str, Any]]):
    name = name.lower()
    if name == "tfidf":
        return TfidfRetriever(documents)
    if name == "bm25":
        return BM25Retriever(documents)
    raise ValueError(f"Unknown retriever: {name}. Use 'tfidf' or 'bm25'.")
