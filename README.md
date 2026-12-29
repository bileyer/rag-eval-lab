# RAG 评测实验室

一个可离线运行的小型 RAG 评测项目：用自建知识库和带证据标注的问题集，比较 **TF-IDF** 与 **BM25** 两种检索基线，并输出检索指标、badcase 和可视化报告。

> 这是个人练习项目，不是生产系统。示例语料是合成的，不包含真实医疗、财务或公司数据。默认答案分数来自抽取式基线，**不是大模型生成结果**。

## 项目目标

RAG 评测要回答三个问题：

1. **检索对不对**：正确证据有没有被召回？
2. **回答有没有依据**：答案是否正确、忠实于检索材料、在无证据时是否拒答？
3. **系统是否可用**：延迟、成本、稳定性如何？

本项目实现了第 1 点，并为第 2 点提供一个可运行的离线 baseline。第 3 点的延迟统计也保留了。

## 功能

- 20 篇合成知识库文档，30 条测试问题，含 6 条多跳问题
- 两种检索基线：TF-IDF（字符 bigram + 英文词项）和 BM25
- 指标：Hit@k、Recall@k、Precision@k、MRR、nDCG@k
- 离线抽取式回答 baseline + 字符 bigram F1
- 自动生成 Markdown 报告、CSV/JSON 明细和 SVG 柱状图
- 7 个 unittest 单元测试
- 无 scikit-learn、无 matplotlib 依赖，只需要 NumPy

## 快速开始

要求：Python 3.11+。

```powershell
cd 02_RAG评测项目
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m unittest discover -s tests -t . -v
python scripts/run_retrieval_eval.py --k 3
```

运行后会生成：

```text
reports/
  summary.csv
  summary.json
  details_tfidf.csv
  details_bm25.csv
  details_tfidf.json
  details_bm25.json
  retrieval_eval_report.md
  metrics.svg
```

想单独看 Top-1：

```powershell
python scripts/run_retrieval_eval.py --k 1 --output-dir reports\k1
```

## 示例结果（Top-3）

| 检索器 | Hit@3 | Recall@3 | MRR | nDCG@3 | Answer Char-F1 |
|---|---:|---:|---:|---:|---:|
| TF-IDF | 0.9667 | 0.9333 | 0.9667 | 0.9409 | 0.2754 |
| BM25 | 0.9667 | 0.9333 | 0.9500 | 0.9259 | 0.2717 |

这些分数只来自 20 篇合成文档，语料规模很小，不能代表真实业务效果。它的价值在于**评测流程可复现、指标解释清楚、badcase 可以定位**。

示例图表和报告：

- [打开检索评测报告](reports/retrieval_eval_report.md)
- ![metrics](reports/metrics.svg)

## 项目结构

```text
02_RAG评测项目/
├─ rag_eval/
│  ├─ retrievers.py     # TF-IDF / BM25
│  ├─ metrics.py        # Hit、Recall、MRR、nDCG
│  ├─ qa.py             # 离线抽取式回答 baseline
│  ├─ evaluator.py      # 逐题评测和汇总
│  ├─ report.py         # Markdown + SVG 报告
│  └─ io_utils.py       # JSONL/CSV/JSON 读写
├─ data/sample/
│  ├─ corpus.jsonl      # 知识库文档
│  └─ questions.jsonl   # 问题、证据文档、参考答案
├─ scripts/
│  └─ run_retrieval_eval.py
├─ tests/
│  ├─ test_metrics.py
│  └─ test_retrievers.py
├─ reports/             # 运行后生成
├─ docs/
│  └─ INTERVIEW_STORY.md
├─ requirements.txt
└─ README.md
```

## 设计说明

### 1. 为什么要分别评检索和生成？

RAG 出错时，可能是：

- 检索没找到正确证据；
- 检索找到了，但模型忽略证据或编造；
- 系统延迟、权限或稳定性问题。

只看最终答案，无法定位是哪一层出的问题。当前项目先测检索，再提供答案 baseline，避免把两类问题混在一起。

### 2. 为什么用字符 bigram？

示例语料是中文技术文档，不引入分词库可以让项目零额外依赖。字符 bigram 对中文技术名词和短查询比较稳定，但对同义改写不敏感；这也是为什么 BM25 不能替代语义检索。

### 3. 为什么答案分低？

`qa.py` 是**抽取式 baseline**：从检索结果里选和问题词项重叠最高的句子。它不会推理、不会改写、不会拒答。Char-F1 低是正常现象，不代表项目失败。

真正的目标是把生成层替换成 LLM，并增加：

- 正确性
- 忠实度 / faithfulness
- 引用正确性
- 拒答准确率
- 幻觉率
- LLM-as-judge 与人工抽检

### 4. 多跳问题

30 条问题中有 6 条多跳问题，标注了两个正确证据。Hit@k 仍看“至少命中一个”，Recall@k 能体现两个证据的覆盖差异。这也是为什么我同时保留 Hit 和 Recall。

## 当前限制

- 语料是合成数据，规模小，指标偏高
- 生成层不是 LLM，只是抽取式 baseline
- 没有接入真实向量数据库
- 没有 unanswerable / 拒答测试集
- 没有 LLM-as-judge 和人工评测
- 没有 Web 界面

这些限制在报告中明确写出，不把“能跑”说成“生产可用”。

## 下一步

1. 接入一个 OpenAI-compatible LLM，生成回答
2. 加 LLM-as-judge 或人工 rubric：正确性、忠实度、引用、拒答
3. 增加不可回答问题和对抗性问题
4. 增加向量检索（embedding）和 rerank
5. 做一个 Streamlit/FastAPI 页面展示逐题结果
6. 扩大语料到 100+ 文档、100+ 问题，重新校准指标

## 面试时怎么讲

先说清楚边界：

> 这是一个 RAG 评测练习项目，主要实现检索层评测和离线答案 baseline，不是生产系统，也没有假装是 LLM 生成。

再讲三层：

> 我把 RAG 评测分成检索、生成、系统三层。检索看 Hit@k、Recall@k、MRR、nDCG；生成看正确性、忠实度、引用和拒答；系统看延迟和成本。

最后讲结果和不足：

> 在 20 篇合成文档、30 条问题上，TF-IDF 和 BM25 的 Hit@3 都是 0.9667，Recall@3 都是 0.9333；但 BM25 的 MRR 和 nDCG 略低。当前生成部分是抽取式 baseline，所以 Answer Char-F1 只有 0.27 左右，下一步要接 LLM 和 LLM-as-judge。

**不要说**“我训练了大模型”或“我做了完整生产级 RAG 系统”。这个项目能证明的是：你知道怎么设计评测集、拆分指标、解释 badcase、写可复现实验。

## 上传到 GitHub

仓库已经初始化并完成首次 commit，只差创建远程仓库。

1. 在 GitHub 新建一个 public repository，例如 `rag-eval-lab`
2. 在本目录执行：

```powershell
git remote add origin https://github.com/<你的用户名>/rag-eval-lab.git
git push -u origin main
```

如果 GitHub 默认分支不是 `main`，按 GitHub 页面提示调整。推送前确认 `data/sample` 里只有合成数据，没有个人真实数据。

## 数据说明

`data/sample` 是自建合成语料，仅用于评测方法练习。不要把真实患者、客户、公司内部文档直接放进公开仓库。
