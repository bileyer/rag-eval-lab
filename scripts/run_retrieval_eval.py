import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from rag_eval.evaluator import evaluate_retriever
from rag_eval.io_utils import read_jsonl, write_csv, write_json
from rag_eval.report import plot_metrics, write_markdown_report


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval baselines on a RAG test set.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data" / "sample")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--retrievers", nargs="+", default=["tfidf", "bm25"])
    parser.add_argument("--no-answer-baseline", action="store_true")
    args = parser.parse_args()

    data_dir = args.data_dir if args.data_dir.is_absolute() else PROJECT_ROOT / args.data_dir
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    corpus = read_jsonl(data_dir / "corpus.jsonl")
    questions = read_jsonl(data_dir / "questions.jsonl")

    summaries = []
    details_by_retriever = {}
    for retriever_name in args.retrievers:
        summary, details = evaluate_retriever(
            corpus,
            questions,
            retriever_name=retriever_name,
            k=args.k,
            include_answer_baseline=not args.no_answer_baseline,
        )
        summaries.append(summary)
        details_by_retriever[retriever_name] = details
        write_json(output_dir / f"details_{retriever_name}.json", details)

        detail_fields = [
            "question_id", "question", "question_type", "gold_doc_ids", "retrieved_doc_ids",
            "hit_at_k", "recall_at_k", "precision_at_k", "mrr", "ndcg_at_k", "latency_ms",
        ]
        if not args.no_answer_baseline:
            detail_fields += ["answer", "gold_answer", "answer_char_f1", "answer_exact_match"]
        write_csv(output_dir / f"details_{retriever_name}.csv", details, detail_fields)

    summary_fields = [
        "retriever", "k", "num_questions", "num_multi_hop", "hit_at_k", "recall_at_k",
        "precision_at_k", "mrr", "ndcg_at_k", "avg_latency_ms", "retrieval_failures",
    ]
    if not args.no_answer_baseline:
        summary_fields += ["answer_char_f1", "answer_exact_match"]

    write_csv(output_dir / "summary.csv", summaries, summary_fields)
    write_json(output_dir / "summary.json", summaries)
    write_markdown_report(output_dir / "retrieval_eval_report.md", summaries, details_by_retriever, args.k)
    plot_metrics(output_dir / "metrics.svg", summaries)

    print(f"Evaluated {len(questions)} questions with k={args.k}")
    for summary in summaries:
        print(
            f"{summary['retriever']:>6} | Hit@{args.k}={summary['hit_at_k']:.4f} | "
            f"Recall@{args.k}={summary['recall_at_k']:.4f} | MRR={summary['mrr']:.4f} | "
            f"nDCG@{args.k}={summary['ndcg_at_k']:.4f} | "
            f"AnswerF1={summary.get('answer_char_f1', 0.0):.4f}"
        )
    print(f"Report written to {output_dir / 'retrieval_eval_report.md'}")


if __name__ == "__main__":
    main()
