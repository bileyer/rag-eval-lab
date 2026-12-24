# Sample data

This directory contains a small **synthetic** corpus for the RAG evaluation exercise.

- `corpus.jsonl`: 20 short documents about RAG, retrieval, agents, and evaluation.
- `questions.jsonl`: 30 questions with `gold_doc_ids` and short reference answers.

No real patient, customer, financial, or company data is included. The corpus is intentionally small so the benchmark runs locally in seconds. The scores are high because the questions and documents share vocabulary; they are not a claim about real-world RAG performance.
