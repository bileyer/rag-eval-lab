# RAG 检索评测报告

本报告使用合成知识库和带证据标注的问题集，比较 TF-IDF 与 BM25 两个检索基线。默认回答分数来自一个离线的抽取式基线，不代表大模型生成质量。

评测集包含单跳问题和多跳问题；多跳问题用两个正确证据衡量覆盖能力。

- 检索深度：Top-1
- 问题数：30
- 指标：Hit@k、Recall@k、MRR、nDCG@k、平均延迟、抽取式答案 Char-F1

## 汇总结果

| Retriever | Hit@k | Recall@k | MRR | nDCG@k | Answer Char-F1 | Avg Latency (ms) | Retrieval Failures |
|---|---:|---:|---:|---:|---:|---:|---:|
| tfidf | 0.9667 | 0.8667 | 0.9667 | 0.9667 | 0.3290 | 0.057 | 1 |
| bm25 | 0.9333 | 0.8333 | 0.9333 | 0.9333 | 0.3173 | 0.044 | 2 |

## Badcase：至少有一个正确答案证据未被召回

| Retriever | Question | Gold docs | Retrieved docs | Type |
|---|---|---|---|---|
| tfidf | 拒答在 RAG 中是什么意思？ | doc12 | doc13 | single_hop |
| bm25 | RAG 是什么？ | doc01 | doc14 | single_hop |
| bm25 | 拒答在 RAG 中是什么意思？ | doc12 | doc13 | single_hop |

## 指标解释

- **Hit@k**：前 k 条中至少命中一条正确证据的问题比例。
- **Recall@k**：正确证据被前 k 条覆盖的比例，多跳问题会更明显地区分检索器。
- **MRR**：第一条正确证据排名倒数的平均值。
- **nDCG@k**：考虑正确证据位置的排序质量。
- **Answer Char-F1**：离线抽取式回答与标准答案的字二元组 F1，仅用于 smoke test。

## 面试时可讲的结论

1. 我把 RAG 评测拆成检索、生成、系统三层；当前仓库实现检索指标和可重复的答案 baseline。
2. 评测集包含单跳和多跳问题，按证据文档标注 gold_doc_ids。
3. 同一评测集同时跑 TF-IDF 和 BM25，比较 Hit/Recall/MRR/nDCG，并输出 badcase。
4. 当前限制：生成部分是可运行的抽取式基线，不是 LLM；下一步接 LLM-as-judge，评估正确性、忠实度、引用和拒答。