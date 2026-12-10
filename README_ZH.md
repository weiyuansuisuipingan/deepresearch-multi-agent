# DeepResearch-Multi-Agent

[English](README.md) | **简体中文**

**面向复杂研究任务的可验证、自纠错多智能体系统（DAG 并发编排 · 三级上下文压缩 · Red-Blue 对抗审查）**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Tests: 10 Passed](https://img.shields.io/badge/Tests-10%2F10%20Passed-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`DeepResearch-Multi-Agent` 是一个轻量、可复现的多智能体深度研究框架，完整实现了 **DAG 任务规划 → 有界并发多源检索 → 跨 Agent 共享向量记忆 → 三级语义压缩 → 结构+语义 NLI 引用门禁 → Red-Blue 对抗审查与正文润色** 闭环，支持离线零密钥测试、4 路消融评测与 FastAPI 交互式演示界面。

---

## 核心特性

- **DAG 拓扑并发编排**（`src/deepresearch/orchestrator.py`）
  - 执行前通过 Kahn 算法做环路校验；独立子节点由 `asyncio.gather` + `asyncio.Semaphore` 控制并发上限，支持单任务超时与全局超时降级。
- **并发多源检索**（`src/deepresearch/search.py`）
  - `MultiSourceSearch` 并发聚合 `WikipediaSearch`（含 `prop=extracts` 完整导语抓取）与 `ArxivSearch`（Atom 学术摘要），同时内置离线 `LocalBM25Search` 与可选 `TavilySearch`，统一 URL 规范化（`normalize_url`）。
- **共享 SQLite + 向量记忆与极性矛盾检测**（`src/deepresearch/memory.py`, `embeddings.py`）
  - 支持 `DashScopeEmbedding`（`qwen3.7-text-embedding-flash` 分批编码与缓存）及离线 `HashingEmbedding` 兜底；先做极性矛盾检测（`>= 0.45`）再做语义去重（`>= 0.85`），并支持按次会话隔离（`clear()`）。
- **三级上下文压缩 + 重排**（`src/deepresearch/compressor.py`）
  - **L1**：批量向量粗筛 + 可选 `DashScopeReranker`（`qwen3.7-text-rerank`）；
  - **L2**：迭代式 TextRank 关键句提取；
  - **L3**：强保留原文引文（`quote`）与规范化 URL。
- **两级 Claim-Evidence 门禁 + Red-Blue 对抗闭环**（`src/deepresearch/agents/`）
  - `VerifierAgent` 同时检验引用 ID 存在性与语义蕴含 NLI（`verify_semantic`），拦截伪引用并触发定向 Re-search 返工；
  - `AdversarialReviewAgent` 配合 `WriterAgent.polish` 完成修复与章节保留润色，自动输出审查前后 `red_blue_diff`。
- **4 路消融评测与 FastAPI 演示面板**（`scripts/evaluate.py`, `scripts/serve_ui.py`）
  - 支持 `react_baseline` / `dag_no_compress` / `dag_no_red_blue` / `full` 四组对照，计算客观 `concept_recall`、Bootstrap 95% 置信区间、Cohen's *d* 与 5 维 LLM-as-Judge 评分。

---

## 消融实验结果

### 1. Red-Blue 对抗审查消融（6 题，结构门禁，Qwen + Wiki/arXiv）

| 实验组 | 门禁通过率 | 平均引用支持率 | LLM-as-Judge（1–5） | 平均 Token | 平均耗时（s） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `no_red_blue` | `0.8333` (5/6) | `0.8125` (`[0.479, 1.0]`) | `3.5167` | `15,073.5` | **`109.02`** |
| `full_red_blue` | **`1.0000` (6/6)** | **`1.0000`** (`[1.0, 1.0]`) | **`3.7033`** | **`14,254.3`** | `115.57` |

### 2. 四路全量消融（6 题，语义 NLI + Qwen3.7 Embedding/Rerank）

| 实验组 | 通过率 | 平均引用支持率 | 客观概念召回率 | 平均证据数 | Judge（1–5） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `react_baseline` | **`0.8333`** | **`0.8333`** | `0.7000` | `3.00` | `3.1600` |
| `dag_no_compress` | `0.3333` | `0.7500` | `0.9000` | **`11.33`** | **`4.1133`** |
| `dag_no_red_blue` | `0.0000` | `0.3958` | `0.8333` | `8.33` | `3.7333` |
| `full` | `0.3333` | `0.4000` | **`0.9333`** | `1.00` | `3.1433` |

- `full` 相比单智能体 `react_baseline`，将客观概念召回率从 `0.7000` 提升至 **`0.9333`**（`Cohen's d = 0.9579`）。
- 完整逐题分析与外部接口限流归因见 [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md)，同题全流程中文生成对比见 [docs/RAG_REPORT_COMPARISON_ZH.md](docs/RAG_REPORT_COMPARISON_ZH.md)。

---

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 运行离线单元测试（10/10，无需 API Key）
python -m pytest -v

# 3. 离线跑通单题研究 + 输出审查前后 Diff
python scripts/run_research.py --question "How does DAG planning with Semaphore concurrency improve DeepResearch efficiency?" --show-diff

# 4. 配置真实 API（复制 .env.example 为 .env 并填入 Key）
cp .env.example .env
python scripts/run_research.py --config configs/qwen_hybrid.yaml --question "How does GRPO differ from PPO?" --show-diff

# 5. 启动 FastAPI 交互式演示界面
python scripts/serve_ui.py --port 8000
```

## 开源协议

本项目基于 [MIT License](LICENSE) 开源。
