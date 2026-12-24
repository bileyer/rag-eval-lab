import time
from typing import Any, Dict, List, Tuple

from .metrics import (
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from .qa import extract_answer, score_answer
from .retrievers import build_retriever
from .text import mean


def evaluate_retriever(
    corpus: List[Dict[str, Any]],
    questions: List[Dict[str, Any]],
    retriever_name: str,
    k: int = 3,
    include_answer_baseline: bool = True,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    retriever = build_retriever(retriever_name, corpus)
    details: List[Dict[str, Any]] = []

    for question in questions:
        start = time.perf_counter()
        results = retriever.retrieve(question["question"], k=k)
        latency_ms = (time.perf_counter() - start) * 1000.0

        retrieved_ids = [result["doc_id"] for result in results]
        relevant_ids = question.get("gold_doc_ids", [])

        item: Dict[str, Any] = {
            "question_id": question["question_id"],
            "question": question["question"],
            "question_type": question.get("question_type", "unknown"),
            "gold_doc_ids": "|".join(relevant_ids),
            "retrieved_doc_ids": "|".join(retrieved_ids),
            "hit_at_k": hit_at_k(relevant_ids, retrieved_ids, k),
            "recall_at_k": recall_at_k(relevant_ids, retrieved_ids, k),
            "precision_at_k": precision_at_k(relevant_ids, retrieved_ids, k),
            "mrr": reciprocal_rank(relevant_ids, retrieved_ids),
            "ndcg_at_k": ndcg_at_k(relevant_ids, retrieved_ids, k),
            "latency_ms": latency_ms,
        }

        if include_answer_baseline:
            prediction = extract_answer(question["question"], results)
            scores = score_answer(prediction, question.get("gold_answer", ""))
            item["answer"] = prediction
            item["gold_answer"] = question.get("gold_answer", "")
            item["answer_char_f1"] = scores["char_f1"]
            item["answer_exact_match"] = scores["exact_match"]

        details.append(item)

    summary: Dict[str, Any] = {
        "retriever": retriever_name,
        "k": k,
        "num_questions": len(questions),
        "num_multi_hop": sum(1 for q in questions if q.get("question_type") == "multi_hop"),
        "hit_at_k": mean(item["hit_at_k"] for item in details),
        "recall_at_k": mean(item["recall_at_k"] for item in details),
        "precision_at_k": mean(item["precision_at_k"] for item in details),
        "mrr": mean(item["mrr"] for item in details),
        "ndcg_at_k": mean(item["ndcg_at_k"] for item in details),
        "avg_latency_ms": mean(item["latency_ms"] for item in details),
        "retrieval_failures": sum(1 for item in details if item["hit_at_k"] == 0),
    }

    if include_answer_baseline:
        summary["answer_char_f1"] = mean(item["answer_char_f1"] for item in details)
        summary["answer_exact_match"] = mean(item["answer_exact_match"] for item in details)

    return summary, details
