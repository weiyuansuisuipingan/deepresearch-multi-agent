<div align="center">

# 🔬 DeepResearch-Multi-Agent

### *从复杂研究问题到可验证、自纠错的深度研究报告*

**简体中文** | [English](README_EN.md)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Asyncio](https://img.shields.io/badge/并发编排-asyncio%20%2B%20DAG-orange?style=flat-square)](src/deepresearch/orchestrator.py)
[![Tests](https://img.shields.io/badge/Tests-11%2F11%20Passed-2ea44f?style=flat-square)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[快速开始](#-快速开始) · [架构与模块](#-架构与工作流) · [技术亮点](#-核心工程亮点) · [审查 Diff 展示](#-red-blue-审查前后对比展示) · [消融实验](#-消融实验结果) · [Web 控制台](#-fastapi-交互式控制台)

</div>

---

> **可验证 DeepResearch = DAG 拓扑并发 + 共享向量记忆 + 三级语义压缩 + 语义 NLI 门禁 + Red-Blue 对抗修复**

| ⚡ **6 大模块** 协同闭环 | 🔍 **跨语言多源** 检索与重排 | ⚔️ **异构双模型** 红蓝对抗与直播 |
| :---: | :---: | :---: |
| Kahn 环校验 DAG + `asyncio.Semaphore` + 4 路模型路由 + 章节润色 | 中文问题自动生成英文短关键词查 Wikipedia (`zh/en`) + arXiv + Qwen3.7 向量/重排 | Red (`deepseek-chat`) × Blue (`qwen-plus-latest`) 跨家族对抗 + SSE 实时进度面板 |

---

## 📖 项目背景与动机

> **“如果一个 Agent 只会搜一次然后拼摘要，那它和普通搜索引擎有什么区别？”**

在开放域深度研究任务中，单轮 RAG 和线性串联 Agent 普遍存在三个痛点：

1. 🔥 **上下文膨胀与噪声淹没** —— 多路检索把大段原文直接塞进 Prompt，关键事实被稀释。
2. 👻 **伪引用与幻觉漂移** —— 模型生成了看似存在的 `[E*]` 引用编号，但原文片段并不真正支持该断言。
3. 📊 **缺少严谨消融评测** —— 只看几个 Demo 案例，缺少单智能体基线、语义蕴含门禁与统计显著性检验。

`DeepResearch-Multi-Agent` 从零构建了可单测、可复现的多智能体深度研究框架：既支持**零密钥离线 CI 验证**（`MockLLMClient` + `LocalBM25Search`），也可通过 YAML **零源码修改切换真实大模型**（Qwen / DeepSeek / OpenAI 兼容接口）。

---

## 💡 架构与工作流

### 六大核心模块

| 模块 | 职责 | 核心实现 |
|---|---|---|
| 🎛️ **Orchestrator** (`orchestrator.py`) | DAG 拓扑并发调度 | Kahn 算法环检测、分波次 `asyncio.gather`、`asyncio.Semaphore` 限流、单任务/全局超时降级 |
| 🗺️ **Planner** (`agents/planner.py`) | 跨语言 DAG 任务拆解 | 保留用户提问语言的 `research_goal`/`title`，并将 `query` 规范化为 3–7 个英文检索关键词，兼容中文问句直搜 Wikipedia/arXiv |
| 🧠 **Shared Memory** (`memory.py`, `embeddings.py`) | 跨 Agent 共享去重记忆 | SQLite + NumPy 向量（`qwen3.7-text-embedding-flash` / 哈希兜底），先检极性矛盾（`>= 0.45`）再判重（`>= 0.85`），支持 `clear()` 会话隔离 |
| 🗜️ **Compressor** (`compressor.py`) | 有界高信噪比压缩 | **L1** 批量向量粗筛 + `qwen3.7-text-rerank` → **L2** 迭代式 TextRank → **L3** 原文 `quote` 强保留 |
| 🛡️ **Semantic Verifier** (`agents/verifier.py`) | 两级引用门禁 | ID 存在性结构校验 + 语义蕴含 NLI 核验（`verify_semantic`），未达标触发定向 Re-search 返工 |
| ⚔️ **异构 Red-Blue + Polish** (`agents/adversarial.py`, `writer.py`) | 跨家族主动对抗降噪 | **Red (`red` 槽位)** 挑刺 → **Blue (`blue` 槽位)** 受记忆库严格约束执行 `ADD/DELETE/MODIFY/VERIFY` + 震荡停机 → `WriterAgent.polish` 保留章节并输出 `red_blue_diff` |

### 全链路数据流

```mermaid
flowchart TD
    Q["🎯 研究问题"] --> P["🗺️ PlannerAgent: DAG 任务拆解"]
    P --> O["🎛️ DAGOrchestrator: Kahn 环校验 + Semaphore 并发"]
    O --> R["🤖 并发 ResearcherAgents"]
    R --> S1["🌐 Wikipedia (prop=extracts)"]
    R --> S2["📄 arXiv Atom 论文"]
    R --> S3["📚 Local BM25 / Tavily"]
    S1 & S2 & S3 --> M[("🧠 SharedMemoryStore: SQLite + 向量去重与矛盾检测")]
    M --> C["🗜️ ContextCompressor: L1 向量/重排 → L2 TextRank → L3 原文引文"]
    C --> W["📝 WriterAgent: 结构化报告 + Claims"]
    W --> V{"🛡️ VerifierAgent: 结构 + 语义 NLI 门禁"}
    V -->|"支持率 < 0.80"| RW["🔁 定向 Re-search 返工"]
    RW --> M
    V -->|"通过"| RB["⚔️ Red-Blue 对抗审查循环（带震荡检测）"]
    RB --> PL["✨ WriterAgent.polish: 章节润色与参考文献保留"]
    PL --> F["📤 最终报告 + 审查前后 Diff + 全量 JSON 轨迹"]
```

---

## ✨ 核心工程亮点

### 1. 先检矛盾再去重的共享记忆（避免对立证据被静默吞掉）
> 如果仅按余弦相似度去重，两条用词相近但结论相反的证据会被误判为重复而丢失。

- 通过 `normalize_url` 统一链接格式（小写协议与域名、去 `www.`、去锚点与 `utm_*` 跟踪参数）。
- 写入前先在 `>= 0.45` 相似度区间做极性/否定词矛盾检测，再在 `>= 0.85` 做冗余去重，确保冲突证据被完整保留给下游核验。

### 2. 结构存在性 + 语义蕴含 NLI 双重引用门禁
> 仅检查 `[E1]` 是否存在于记忆库中，无法拦截“URL 存在但内容其实不支持结论”的伪引用。

- **第一道门（`verify`）**：校验每条 `Claim` 引用的 `[E*]` 均真实存在于 `SharedMemoryStore`。
- **第二道门（`verify_semantic`）**：将已入库的 `(Claim, Evidence.snippet)` 批量送入 NLI 蕴含判定，剔除或打回语义不成立的伪引用。

### 3. 配置驱动的强弱与异构红蓝模型路由
```yaml
# configs/heterogeneous_adversarial.yaml
llm:
  provider: "openai_compatible"
  base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
  api_key_env: "QWEN_API_KEY"
  strong_model: "qwen-plus-latest" # 负责 DAG Planner 与 Judge
  fast_model: "qwen-flash"         # 负责并发 Researcher、Writer 与语义 NLI
  red_model: "deepseek-chat"       # 异构 Red Agent（跨模型家族防同源盲区）
  red_base_url: "https://api.deepseek.com/v1"
  red_api_key_env: "DEEPSEEK_API_KEY"
  blue_model: "qwen-plus-latest"   # 受证据约束的 Blue Agent 修订模型

search:
  backend: "multi"                 # Wikipedia (zh/en extracts) + arXiv 并发检索

retrieval:
  embedding_provider: "dashscope"  # qwen3.7-text-embedding-flash（分批编码 + 缓存）
  rerank_provider: "dashscope"     # qwen3.7-text-rerank
```

---

## ⚔️ Red-Blue 审查前后对比与最新测试报告

### 最新实测生成样例（可直接点击阅读）

- 🆕 **[中文实测：什么是 RL（Qwen × DeepSeek 异构对抗版）](docs/samples/hetero_rl_report.md)** — 使用 `configs/heterogeneous_adversarial.yaml`（`deepseek-chat` 担任 Red 审查），自动拆解 4 个 DAG 并发子任务，采集 `18` 条 Wikipedia/arXiv 证据，**`7/7` 条 Claim 全通过结构+语义 NLI 门禁（`citation_support_rate = 1.0`）**，输出完整中文报告（耗时 `148.02s`）。
- 📄 **[英文实测：RAG 如何减少大模型幻觉（含 4 → 0 对抗修复）](docs/samples/qwen_v2_fixed_report.md)** — Red-Blue 审查检出并清理 `4` 处未充分支撑断言/冗余引用（`red_findings_before = 4 → red_findings_after = 0`），经 `polish` 完整保留章节结构，最终 **`3/3`（`1.0`）** 通过门禁。

<details>
<summary><b>点击展开 RAG 真实审查前后 Unified Diff（来自实测输出）</b></summary>

```diff
--- before_red_blue.md
+++ after_red_blue.md
@@ -1,13 +1,12 @@
 ## Overview
-Retrieval-Augmented Generation (RAG) reduces hallucinations in Large Language Models (LLMs) by shifting the epistemic foundation of generation from internal parametric knowledge to external, verifiable evidence... However, this mitigation is not absolute and depends critically on retrieval quality, query formulation, and system design.
+Retrieval-Augmented Generation (RAG) reduces hallucinations in Large Language Models (LLMs) by shifting reliance from internal parametric knowledge to external evidence mediation...
 
 ## Core Mechanisms
-- **Generative Misinterpretation**: Even when relevant documents are retrieved, the LLM may misinterpret, overgeneralize, or fabricate content during generation...
+（已删除缺少 [E*] 证据支撑的断言）
 
 ## References
 - [E1] Blended RAG: Improving RAG Accuracy with Semantic Search and Hybrid Query-Based Retrievers (arXiv:2404.07220v2)
 - [E2] Optimizing Query Generation for Enhanced Document Retrieval in RAG (arXiv:2407.12325v1)
-- [E3] Glossary of artificial intelligence (Wikipedia)
```

</details>

---

## 📊 消融实验结果

### 实验 A：Red-Blue 对抗审查消融（6 题，结构门禁，Qwen + Wiki/arXiv）

| 实验组 | 门禁通过率 | 平均引用支持率（95% CI） | LLM-as-Judge（1–5） | 平均 Token | 平均耗时（s） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `no_red_blue` | `0.8333` (5/6) | `0.8125` (`[0.4792, 1.0]`) | `3.5167` | `15,073.5` | **`109.02`** |
| `full_red_blue` | **`1.0000` (6/6)** | **`1.0000`** (`[1.0, 1.0]`) | **`3.7033`** | **`14,254.3`** | `115.57` |

- **引用支持率效应量**：**`Cohen's d = 0.661`**（平均仅增加 `+6.55s` 耗时）。

### 实验 B：四路全量消融（6 题，语义 NLI + Qwen3.7 向量与重排）

| 实验组 | 通过率 | 平均引用支持率 | 客观概念召回率 | 平均证据数 | 平均 Token | Judge（1–5） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `react_baseline` | **`0.8333`** | **`0.8333`** | `0.7000` | `3.00` | **`1,810.2`** | `3.1600` |
| `dag_no_compress` | `0.3333` | `0.7500` | `0.9000` | **`11.33`** | `28,696.0` | **`4.1133`** |
| `dag_no_red_blue` | `0.0000` | `0.3958` | `0.8333` | `8.33` | `27,021.2` | `3.7333` |
| `full` | `0.3333` | `0.4000` | **`0.9333`** | `1.00` | `13,676.8` | `3.1433` |

- **`full` 相比单智能体 `react_baseline`**：客观概念召回率从 `0.7000` 提升至 **`0.9333`**（**`Cohen's d = 0.9579`**）。
- 完整逐题分析（含 65 分钟连续压测后段外部 arXiv/Wikipedia 接口限流导致部分题目 `evidences = 0` 的复盘）详见 [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md)，同题全流程中文生成对比见 [docs/RAG_REPORT_COMPARISON_ZH.md](docs/RAG_REPORT_COMPARISON_ZH.md)。

---

## 🖥️ FastAPI 实时流式交互控制台（SSE）

内置单页 Web 控制台，支持自主输入中/英文研究问题、切换配置（`异构红蓝对抗 Qwen × DeepSeek` / `Qwen 强弱混合` / `DeepSeek 多源` / `离线 Mock`），通过 **SSE 实时推送** 5 阶段进度条与 DAG 子任务状态，并在完成后切换查看 **最终研究报告**、**Red-Blue 审查与 Diff（含 Red/Blue 模型标识）**、**DAG 子任务详情**、**检索证据库** 与 **全流程时间线**：

```bash
python scripts/serve_ui.py --host 127.0.0.1 --port 8000
# 浏览器打开 http://127.0.0.1:8000
```

---

## 🚀 快速开始

```bash
# 1. 克隆项目并安装依赖
git clone https://github.com/weiyuansuisuipingan/deepresearch-multi-agent.git
cd deepresearch-multi-agent
pip install -r requirements.txt

# 2. 运行离线单元测试（10/10，无需 API Key）
python -m pytest -v

# 3. 离线跑通单题研究 + 查看审查前后 Diff
python scripts/run_research.py \
    --question "How does DAG planning with Semaphore concurrency improve DeepResearch efficiency?" \
    --show-diff

# 4. 运行真实大模型 + Wikipedia/arXiv 并发多源研究
cp .env.example .env   # 填入 QWEN_API_KEY 或 DEEPSEEK_API_KEY
python scripts/run_research.py \
    --config configs/qwen_hybrid.yaml \
    --question "How does GRPO differ from PPO?" \
    --show-diff

# 5. 运行 4 路消融评测（20 题评测集位于 data/sample_eval.jsonl）
python scripts/evaluate.py \
    --config configs/qwen_hybrid.yaml \
    --ablations react_baseline,dag_no_compress,dag_no_red_blue,full \
    --limit 6 \
    --judge
```

---

## 📁 仓库结构

```text
deepresearch-multi-agent/
├── 📁 configs/                       # 模型、检索与编排 YAML 配置
│   ├── default.yaml                  # 离线确定性 MockLLM + LocalBM25
│   ├── heterogeneous_adversarial.yaml # Qwen × DeepSeek 异构红蓝对抗配置
│   ├── qwen_hybrid.yaml              # Qwen 强弱路由 + Qwen3.7 向量/重排 + Wiki/arXiv
│   ├── deepseek_multi.yaml           # DeepSeek + Wiki/arXiv 多源检索
│   └── deepseek_wiki.yaml            # DeepSeek + Wikipedia
├── 📁 data/
│   ├── sample_corpus.jsonl           # 离线 BM25 测试语料
│   └── sample_eval.jsonl             # 20 道大模型研究评测集（含参考关键词）
├── 📁 docs/
│   ├── 📁 samples/                   # 最新脱敏实测报告样例
│   │   ├── hetero_rl_report.md       # 中文「什么是rl」Qwen×DeepSeek 异构实测报告
│   │   └── qwen_v2_fixed_report.md   # 英文 RAG 幻觉报告（含 Red-Blue 修复）
│   ├── ARCHITECTURE.md               # 系统架构图与工程取舍说明
│   ├── EXPERIMENT_REPORT.md          # 消融实验数据与失败根因分析
│   └── RAG_REPORT_COMPARISON_ZH.md   # 同题全流程中文生成对比
├── 📁 scripts/
│   ├── run_research.py               # 单题研究 CLI（--show-diff, --persist-memory）
│   ├── evaluate.py                   # 4 路消融 + Bootstrap 95% CI + Cohen's d + Judge
│   └── serve_ui.py                   # FastAPI + SSE 实时交互控制台
├── 📁 src/deepresearch/
│   ├── 📁 agents/                    # planner, researcher, writer, verifier, adversarial
│   ├── compressor.py                 # L1 向量/重排 → L2 TextRank → L3 原文引文
│   ├── config.py                     # Pydantic 配置加载与 .env 读取
│   ├── embeddings.py                 # HashingEmbedding, DashScopeEmbedding, DashScopeReranker
│   ├── llm.py                        # OpenAICompatibleClient + MockLLMClient
│   ├── memory.py                     # SharedMemoryStore（SQLite + NumPy 去重与矛盾检测）
│   ├── orchestrator.py               # DAGOrchestrator（Kahn 环检测 + Semaphore）
│   ├── pipeline.py                   # DeepResearchPipeline + SingleAgentReActBaseline
│   ├── schemas.py                    # Pydantic 数据契约
│   └── search.py                     # LocalBM25, Wikipedia (extracts), arXiv, MultiSource, Tavily
├── 📁 tests/                         # 11 个离线单元测试
├── .env.example
├── .gitignore
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## 📄 开源协议

本项目基于 [MIT License](LICENSE) 开源。
