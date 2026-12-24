import math
from typing import Iterable, List, Sequence


def _relevant_set(relevant: Iterable[str]) -> set[str]:
    return set(relevant)


def hit_at_k(relevant: Iterable[str], retrieved: Sequence[str], k: int) -> float:
    relevant_set = _relevant_set(relevant)
    if not relevant_set:
        return 0.0
    return float(any(doc_id in relevant_set for doc_id in list(retrieved)[:k]))


def recall_at_k(relevant: Iterable[str], retrieved: Sequence[str], k: int) -> float:
    relevant_set = _relevant_set(relevant)
    if not relevant_set:
        return 0.0
    found = sum(1 for doc_id in list(retrieved)[:k] if doc_id in relevant_set)
    return found / len(relevant_set)


def reciprocal_rank(relevant: Iterable[str], retrieved: Sequence[str]) -> float:
    relevant_set = _relevant_set(relevant)
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant: Iterable[str], retrieved: Sequence[str], k: int) -> float:
    relevant_set = _relevant_set(relevant)
    if not relevant_set:
        return 0.0
    ranked = list(retrieved)[:k]
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, doc_id in enumerate(ranked, start=1)
        if doc_id in relevant_set
    )
    ideal_count = min(len(relevant_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    return dcg / idcg if idcg else 0.0


def precision_at_k(relevant: Iterable[str], retrieved: Sequence[str], k: int) -> float:
    relevant_set = _relevant_set(relevant)
    ranked = list(retrieved)[:k]
    if not ranked:
        return 0.0
    return sum(1 for doc_id in ranked if doc_id in relevant_set) / len(ranked)
