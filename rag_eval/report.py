from pathlib import Path
from typing import Any, Dict, List


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_markdown_report(
    path: Path,
    summaries: List[Dict[str, Any]],
    details_by_retriever: Dict[str, List[Dict[str, Any]]],
    k: int,
) -> None:
    lines: List[str] = []
    lines.append("# RAG 检索评测报告\n")
    lines.append(
        "本报告使用合成知识库和带证据标注的问题集，比较 TF-IDF 与 BM25 两个检索基线。"
        "默认回答分数来自一个离线的抽取式基线，不代表大模型生成质量。\n"
    )
    lines.append("评测集包含单跳问题和多跳问题；多跳问题用两个正确证据衡量覆盖能力。\n")
    lines.append(f"- 检索深度：Top-{k}")
    lines.append(f"- 问题数：{summaries[0]['num_questions'] if summaries else 0}")
    lines.append("- 指标：Hit@k、Recall@k、MRR、nDCG@k、平均延迟、抽取式答案 Char-F1\n")

    lines.append("## 汇总结果\n")
    lines.append("| Retriever | Hit@k | Recall@k | MRR | nDCG@k | Answer Char-F1 | Avg Latency (ms) | Retrieval Failures |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for summary in summaries:
        lines.append(
            "| {retriever} | {hit_at_k} | {recall_at_k} | {mrr} | {ndcg_at_k} | "
            "{answer_char_f1} | {avg_latency_ms} | {retrieval_failures} |".format(
                retriever=summary["retriever"],
                hit_at_k=_fmt(summary["hit_at_k"]),
                recall_at_k=_fmt(summary["recall_at_k"]),
                mrr=_fmt(summary["mrr"]),
                ndcg_at_k=_fmt(summary["ndcg_at_k"]),
                answer_char_f1=_fmt(summary.get("answer_char_f1", 0.0)),
                avg_latency_ms=f"{summary['avg_latency_ms']:.3f}",
                retrieval_failures=summary["retrieval_failures"],
            )
        )
    lines.append("")

    lines.append("## Badcase：至少有一个正确答案证据未被召回\n")
    lines.append("| Retriever | Question | Gold docs | Retrieved docs | Type |")
    lines.append("|---|---|---|---|---|")
    shown = 0
    for retriever_name, details in details_by_retriever.items():
        for item in details:
            if item["hit_at_k"] == 0 and shown < 8:
                lines.append(
                    f"| {retriever_name} | {item['question']} | "
                    f"{item['gold_doc_ids'].replace('|', ', ')} | "
                    f"{item['retrieved_doc_ids'].replace('|', ', ')} | {item['question_type']} |"
                )
                shown += 1
    if shown == 0:
        lines.append("| - | 无 | - | - | - |")
    lines.append("")

    lines.append("## 指标解释\n")
    lines.append("- **Hit@k**：前 k 条中至少命中一条正确证据的问题比例。")
    lines.append("- **Recall@k**：正确证据被前 k 条覆盖的比例，多跳问题会更明显地区分检索器。")
    lines.append("- **MRR**：第一条正确证据排名倒数的平均值。")
    lines.append("- **nDCG@k**：考虑正确证据位置的排序质量。")
    lines.append("- **Answer Char-F1**：离线抽取式回答与标准答案的字二元组 F1，仅用于 smoke test。")
    lines.append("")
    lines.append("## 面试时可讲的结论\n")
    lines.append(
        "1. 我把 RAG 评测拆成检索、生成、系统三层；当前仓库实现检索指标和可重复的答案 baseline。\n"
        "2. 评测集包含单跳和多跳问题，按证据文档标注 gold_doc_ids。\n"
        "3. 同一评测集同时跑 TF-IDF 和 BM25，比较 Hit/Recall/MRR/nDCG，并输出 badcase。\n"
        "4. 当前限制：生成部分是可运行的抽取式基线，不是 LLM；下一步接 LLM-as-judge，"
        "评估正确性、忠实度、引用和拒答。"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def plot_metrics(path: Path, summaries: List[Dict[str, Any]]) -> None:
    """Render a small dependency-free SVG bar chart."""
    if not summaries:
        return

    metrics = ["hit_at_k", "recall_at_k", "mrr", "ndcg_at_k", "answer_char_f1"]
    labels = ["Hit@k", "Recall@k", "MRR", "nDCG@k", "Answer F1"]
    colors = ["#2B7A78", "#E07A5F", "#3D5A80"]
    width, height = 920, 500
    left, right, top, bottom = 75, 40, 55, 75
    plot_width = width - left - right
    plot_height = height - top - bottom
    group_width = plot_width / len(metrics)
    bar_width = group_width * 0.68 / max(1, len(summaries))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="460" y="30" text-anchor="middle" font-family="Arial" font-size="19" fill="#17324D">RAG retrieval evaluation baseline</text>',
    ]
    for tick in range(0, 6):
        value = tick / 5
        y = top + plot_height * (1 - value)
        parts.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}" '
            'stroke="#D8E1E8" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-family="Arial" '
            f'font-size="11" fill="#667482">{value:.1f}</text>'
        )

    for metric_index, (metric, label) in enumerate(zip(metrics, labels)):
        group_center = left + group_width * (metric_index + 0.5)
        for series_index, summary in enumerate(summaries):
            value = max(0.0, min(1.0, summary.get(metric, 0.0)))
            bar_height = plot_height * value
            x = group_center - (len(summaries) * bar_width) / 2 + series_index * bar_width
            y = top + plot_height - bar_height
            parts.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_width:.1f}" '
                f'height="{bar_height:.1f}" fill="{colors[series_index % len(colors)]}" rx="2"/>'
            )
            parts.append(
                f'<text x="{x + bar_width / 2:.1f}" y="{y - 5:.1f}" text-anchor="middle" '
                f'font-family="Arial" font-size="10" fill="#2F3A45">{value:.2f}</text>'
            )
        parts.append(
            f'<text x="{group_center:.1f}" y="{height - 38}" text-anchor="middle" '
            f'font-family="Arial" font-size="13" fill="#2F3A45">{label}</text>'
        )

    legend_x = left
    for series_index, summary in enumerate(summaries):
        y = height - 14
        parts.append(
            f'<rect x="{legend_x}" y="{y - 10}" width="12" height="12" '
            f'fill="{colors[series_index % len(colors)]}"/>'
        )
        parts.append(
            f'<text x="{legend_x + 18}" y="{y}" font-family="Arial" font-size="12" '
            f'fill="#2F3A45">{summary["retriever"]}</text>'
        )
        legend_x += 110

    parts.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")
