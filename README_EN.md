<div align="center">

# 🔬 DeepResearch-Multi-Agent

### *From Complex Research Queries to Verifiable, Self-Correcting Reports*

[简体中文](README.md) | **English**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Asyncio](https://img.shields.io/badge/Concurrency-asyncio%20%2B%20DAG-orange?style=flat-square)](src/deepresearch/orchestrator.py)
[![Tests](https://img.shields.io/badge/Tests-11%2F11%20Passed-2ea44f?style=flat-square)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[Quick Start](#-quick-start) · [Architecture](#-architecture) · [Core Highlights](#-engineering-highlights) · [Red-Blue Diff](#-red-blue-before--after-showcase) · [Benchmarks](#-empirical-ablation-results) · [Web UI](#-interactive-fastapi-workbench)

</div>

---

> **Verifiable DeepResearch = DAG Concurrency + Shared Vector Memory + 3-Level Compression + Semantic NLI Gate + Red-Blue Adversarial Repair**

| ⚡ **6-Module** Pipeline | 🔍 **Multi-Source** Retrieval | 🧪 **4-Way** Ablation Harness |
| :---: | :---: | :---: |
| Kahn-validated DAG + `asyncio.Semaphore` + Strong/Fast LLM routing + Prose Polish | Concurrent Wikipedia (`prop=extracts`) + arXiv + Local BM25 / Tavily + Qwen3.7 Embed & Rerank | `react_baseline` vs `dag_no_compress` vs `dag_no_red_blue` vs `full` with Bootstrap 95% CI & Cohen's *d* |

---

## 📖 Background & Motivation

> **"If an agent only runs a single search and summarizes snippets, how is it better than a search box?"**

Standard single-turn RAG and linear agent chains struggle on open-ended research tasks due to three systemic bottlenecks:

1. 🔥 **Context Bloat & Signal Dilution** — Multi-source retrieval dumps long documents into prompts, burying key facts in noise.
2. 👻 **Pseudo-Citations & Hallucination Drift** — Models cite real `[E*]` IDs whose underlying text does not actually support the generated claim.
3. 📊 **Unreproducible Benchmarks** — Many agent demos lack controlled baselines, semantic entailment checks, or statistical significance intervals.

`DeepResearch-Multi-Agent` builds a clean, testable, end-to-end research pipeline with **offline deterministic CI support** (`MockLLMClient` + `LocalBM25Search`) and **zero-code switching** to live models (Qwen / DeepSeek / OpenAI-compatible).

---

## 💡 Architecture & Workflow

### Six Core Modules

| Module | Responsibility | Key Techniques |
|---|---|---|
| 🎛️ **Orchestrator** (`orchestrator.py`) | Topological concurrent execution | Kahn cycle guard, wave-based `asyncio.gather`, `asyncio.Semaphore`, task & global timeouts |
| 🗺️ **Planner** (`agents/planner.py`) | Research task decomposition | Structured JSON DAG (`depends_on`), parallelizable sub-tasks + synthesis nodes |
| 🧠 **Shared Memory** (`memory.py`, `embeddings.py`) | Cross-agent deduplicated store | SQLite + NumPy vectors (`qwen3.7-text-embedding-flash` / hash fallback), polarity conflict check (`>= 0.45`) before dedup (`>= 0.85`), `clear()` session isolation |
| 🗜️ **Compressor** (`compressor.py`) | Bounded high-signal context | **L1** batched vector filter + `qwen3.7-text-rerank` → **L2** iterative TextRank → **L3** verbatim `quote` preservation |
| 🛡️ **Semantic Verifier** (`agents/verifier.py`) | Two-stage citation gate | Structural ID check + LLM Semantic NLI Entailment (`verify_semantic`), triggering targeted re-search on failure |
| ⚔️ **Red-Blue + Polish** (`agents/adversarial.py`, `writer.py`) | Active hallucination suppression | Red critique → Blue `ADD/DELETE/MODIFY/VERIFY` with oscillation guard → `WriterAgent.polish` + unified `red_blue_diff` |

### End-to-End Pipeline

```mermaid
flowchart TD
    Q["🎯 Research Question"] --> P["🗺️ PlannerAgent: DAG Decomposition"]
    P --> O["🎛️ DAGOrchestrator: Kahn Check + Semaphore Waves"]
    O --> R["🤖 Parallel Researchers"]
    R --> S1["🌐 Wikipedia (prop=extracts)"]
    R --> S2["📄 arXiv Atom API"]
    R --> S3["📚 Local BM25 / Tavily"]
    S1 & S2 & S3 --> M[("🧠 SharedMemoryStore: SQLite + Vector Dedup & Conflict Check")]
    M --> C["🗜️ ContextCompressor: L1 Embed/Rerank → L2 TextRank → L3 Quote"]
    C --> W["📝 WriterAgent: Structured Markdown + Claims"]
    W --> V{"🛡️ VerifierAgent: Structural + Semantic NLI Gate"}
    V -->|"Support Rate < 0.80"| RW["🔁 Targeted Re-search"]
    RW --> M
    V -->|"Pass"| RB["⚔️ Red-Blue Adversarial Loop (Oscillation Guard)"]
    RB --> PL["✨ WriterAgent.polish: Prose Preservation + References"]
    PL --> F["📤 Final Report + Before/After Diff + JSON Trace"]
```

---

## ✨ Engineering Highlights

### 1. Polarity-Aware Shared Memory (Catching Contradictions Before Deduplicating)
> Naive cosine deduplication silently discards contradictory evidence when two sources share high lexical overlap.

- Canonicalizes URLs via `normalize_url` (lowercasing scheme/host, stripping `www.`, fragments, and `utm_*` tracking parameters).
- Evaluates negation/polarity conflicts (`>= 0.45` similarity) **before** deduplicating (`>= 0.85`), ensuring conflicting claims are flagged and preserved for downstream verification.

### 2. Two-Stage Citation Gate: Structural + Semantic NLI
> Checking only whether `[E1]` exists in memory misses pseudo-citations where a source exists but does not entail the claim.

- **Stage A (`verify`)**: Verifies every `Claim` cites valid evidence IDs in `SharedMemoryStore`.
- **Stage B (`verify_semantic`)**: Batches grounded `(Claim, Evidence.snippet)` pairs through fast NLI entailment checks, rejecting unsupported attributions back to targeted re-search or Red-Blue repair.

### 3. Strong/Fast & Heterogeneous Red-Blue Model Routing via YAML
```yaml
# configs/heterogeneous_adversarial.yaml
llm:
  provider: "openai_compatible"
  base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
  api_key_env: "QWEN_API_KEY"
  strong_model: "qwen-plus-latest" # DAG Planner & Judge
  fast_model: "qwen-flash"         # Parallel Researchers, Writer, Semantic NLI
  red_model: "deepseek-chat"       # Cross-family Red Agent (anti-echo-chamber)
  red_base_url: "https://api.deepseek.com/v1"
  red_api_key_env: "DEEPSEEK_API_KEY"
  blue_model: "qwen-plus-latest"   # Evidence-constrained Blue Agent

search:
  backend: "multi"                 # Concurrent Wikipedia (zh/en extracts) + arXiv

retrieval:
  embedding_provider: "dashscope"  # qwen3.7-text-embedding-flash (batched + cached)
  rerank_provider: "dashscope"     # qwen3.7-text-rerank
```

---

## ⚔️ Red-Blue Showcase & Latest Verified Reports

### Latest Generated Report Samples

- 🆕 **[Chinese Sample: "什么是rl" (Qwen × DeepSeek Heterogeneous Review)](docs/samples/hetero_rl_report.md)** — Executed via `configs/heterogeneous_adversarial.yaml` (`deepseek-chat` Red Agent), planned 4 concurrent DAG tasks, gathered `18` Wikipedia/arXiv evidences, and achieved **`7/7` (`1.0`)** structural + semantic NLI grounding in `148.02s`.
- 📄 **[English Sample: RAG Hallucination Mitigation (4 → 0 Red-Blue Repair)](docs/samples/qwen_v2_fixed_report.md)** — Caught **4** ungrounded/redundant items (`red_findings_before = 4 → red_findings_after = 0`), pruned an ungrounded assertion (`Generative Misinterpretation`), and preserved multi-section prose with `1.0` (`3/3`) citation support.

<details>
<summary><b>Click to expand real RAG Before / After unified diff</b></summary>

```diff
--- before_red_blue.md
+++ after_red_blue.md
@@ -1,13 +1,12 @@
 ## Overview
-Retrieval-Augmented Generation (RAG) reduces hallucinations in Large Language Models (LLMs) by shifting the epistemic foundation of generation from internal parametric knowledge to external, verifiable evidence. This architectural reconfiguration aims to ground LLM outputs in retrieved documents, thereby constraining responses to factual content derived from a knowledge base rather than unverified model parameters [E1][E2]. However, this mitigation is not absolute and depends critically on retrieval quality, query formulation, and system design.
+Retrieval-Augmented Generation (RAG) reduces hallucinations in Large Language Models (LLMs) by shifting reliance from internal parametric knowledge to external evidence mediation. This architectural reconfiguration aims to ground LLM outputs in retrieved documents, thereby constraining responses to factual content derived from a knowledge base rather than unverified model parameters [E1][E2].
 
 ## Core Mechanisms
 RAG mitigates hallucinations through a two-stage process: (1) retrieval of relevant documents from an external knowledge base using a retriever, and (2) generation of answers conditioned on the retrieved context. By anchoring responses in externally sourced information, RAG reduces reliance on potentially inaccurate or fabricated internal knowledge [E1][E2]. The core idea is that if the LLM generates based on a reliable document, the likelihood of hallucination decreases—provided the retrieved content is accurate and relevant.
 
 However, the effectiveness of this mechanism hinges on several factors:
-- **Query Quality**: Vague or ambiguous queries lead to retrieval of irrelevant or low-quality documents, undermining accuracy even with a high-quality knowledge base [E2].
-- **Retriever Performance**: As corpus size increases, retrieval noise and low-relevance documents degrade performance, contributing to hallucinations [E1].
-- **Generative Misinterpretation**: Even when relevant documents are retrieved, the LLM may misinterpret, overgeneralize, or fabricate content during generation, especially if the context is ambiguous or incomplete.
+- **Query Quality**: Vague or ambiguous queries can lead to retrieval of irrelevant or low-quality documents, undermining RAG's ability to mitigate hallucinations [E2].
+- **Retriever Performance**: Retrieval noise and low-relevance documents, especially in large-scale corpora, degrade RAG performance and contribute to hallucinations [E1].
 
 ## Empirical Evidence & Limitations
 Empirical support for RAG’s role in reducing hallucinations is limited but suggestive. Two key studies provide indirect validation:
@@ -24,4 +23,3 @@
 ## References
 - [E1] Blended RAG: Improving RAG Accuracy with Semantic Search and Hybrid Query-Based Retrievers (arXiv:2404.07220v2)
 - [E2] Optimizing Query Generation for Enhanced Document Retrieval in RAG (arXiv:2407.12325v1)
-- [E3] Glossary of artificial intelligence (Wikipedia)
```

</details>

---

## 📊 Empirical Ablation Results

### Experiment A — Red-Blue Review Ablation (`n = 6`, Structural Gate, Qwen + Wiki/arXiv)

| Arm | Citation Gate Pass Rate | Mean Support Rate (95% CI) | LLM-as-Judge (1–5) | Avg Tokens | Avg Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `no_red_blue` | `0.8333` (5/6) | `0.8125` (`[0.4792, 1.0]`) | `3.5167` | `15,073.5` | **`109.02`** |
| `full_red_blue` | **`1.0000` (6/6)** | **`1.0000`** (`[1.0, 1.0]`) | **`3.7033`** | **`14,254.3`** | `115.57` |

- **Support Rate Effect Size**: **`Cohen's d = 0.661`** (with only `+6.55s` latency overhead).

### Experiment B — 4-Way Ablation (`n = 6`, Semantic NLI + Qwen3.7 Embed/Rerank)

| Arm | Pass Rate | Mean Support Rate | Concept Recall | Avg Evidences | Avg Tokens | Judge (1–5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `react_baseline` | **`0.8333`** | **`0.8333`** | `0.7000` | `3.00` | **`1,810.2`** | `3.1600` |
| `dag_no_compress` | `0.3333` | `0.7500` | `0.9000` | **`11.33`** | `28,696.0` | **`4.1133`** |
| `dag_no_red_blue` | `0.0000` | `0.3958` | `0.8333` | `8.33` | `27,021.2` | `3.7333` |
| `full` | `0.3333` | `0.4000` | **`0.9333`** | `1.00` | `13,676.8` | `3.1433` |

- **Concept Recall Effect Size (`full` vs `react_baseline`)**: **`Cohen's d = 0.9579`** (`0.7000 → 0.9333`).
- Turning on strict `verify_semantic` NLI exposed pseudo-citations hidden by structural checks, while external arXiv/Wikipedia rate-limiting during the 65-minute 24-run sweep caused `evidences = 0` on 3 later questions in `full`. Full breakdowns & per-question analysis are documented in [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md).

---

## 🖥️ Interactive FastAPI SSE Workbench

Launch the built-in FastAPI dashboard with **real-time SSE progress streaming** across all 5 pipeline stages, live DAG sub-task cards, Red/Blue model badges, **Final Report**, **Before/After Diff**, **Evidences**, and **Execution Timeline**:

```bash
python scripts/serve_ui.py --host 127.0.0.1 --port 8000
# Open http://127.0.0.1:8000
```

---

## 🚀 Quick Start

```bash
# 1. Clone & install dependencies
git clone https://github.com/weiyuansuisuipingan/deepresearch-multi-agent.git
cd deepresearch-multi-agent
pip install -r requirements.txt

# 2. Run offline unit tests (10/10, zero API keys required)
python -m pytest -v

# 3. Run offline single-query demo + unified Before/After Diff
python scripts/run_research.py \
    --question "How does DAG planning with Semaphore concurrency improve DeepResearch efficiency?" \
    --show-diff

# 4. Run live LLM + Wikipedia/arXiv research
cp .env.example .env   # Add QWEN_API_KEY or DEEPSEEK_API_KEY
python scripts/run_research.py \
    --config configs/qwen_hybrid.yaml \
    --question "How does GRPO differ from PPO?" \
    --show-diff

# 5. Run 4-way ablation evaluation (20-question suite in data/sample_eval.jsonl)
python scripts/evaluate.py \
    --config configs/qwen_hybrid.yaml \
    --ablations react_baseline,dag_no_compress,dag_no_red_blue,full \
    --limit 6 \
    --judge
```

---

## 📁 Repository Structure

```text
deepresearch-multi-agent/
├── 📁 configs/                       # Model, retrieval & orchestrator YAML configs
│   ├── default.yaml                  # Offline deterministic MockLLM + LocalBM25
│   ├── heterogeneous_adversarial.yaml # Cross-family Qwen × DeepSeek Red-Blue config
│   ├── qwen_hybrid.yaml              # Qwen strong/fast + Qwen3.7 Embed/Rerank + Wiki/arXiv
│   ├── deepseek_multi.yaml           # DeepSeek + Wiki/arXiv multi-source
│   └── deepseek_wiki.yaml            # DeepSeek + Wikipedia
├── 📁 data/
│   ├── sample_corpus.jsonl           # Offline BM25 corpus
│   └── sample_eval.jsonl             # 20 LLM research questions + reference keywords
├── 📁 docs/
│   ├── 📁 samples/                   # Sanitized latest verified report samples
│   │   ├── hetero_rl_report.md       # Chinese "什么是rl" Qwen × DeepSeek report
│   │   └── qwen_v2_fixed_report.md   # English RAG report with Red-Blue repair
│   ├── ARCHITECTURE.md               # System diagram & engineering trade-offs
│   ├── EXPERIMENT_REPORT.md          # Ablation tables & failure root-cause analysis
│   └── RAG_REPORT_COMPARISON_ZH.md   # Full Chinese v1 vs v2 before/after comparison
├── 📁 scripts/
│   ├── run_research.py               # Single-query CLI (--show-diff, --persist-memory)
│   ├── evaluate.py                   # 4-way ablation + Bootstrap 95% CI + Cohen's d + Judge
│   └── serve_ui.py                   # FastAPI + SSE real-time interactive workbench
├── 📁 src/deepresearch/
│   ├── 📁 agents/                    # planner, researcher, writer, verifier, adversarial
│   ├── compressor.py                 # L1 Embed/Rerank → L2 TextRank → L3 Quote
│   ├── config.py                     # Pydantic config + .env loader
│   ├── embeddings.py                 # HashingEmbedding, DashScopeEmbedding, DashScopeReranker
│   ├── llm.py                        # OpenAICompatibleClient + MockLLMClient
│   ├── memory.py                     # SharedMemoryStore (SQLite + NumPy dedup & conflict check)
│   ├── orchestrator.py               # DAGOrchestrator (Kahn cycle guard + Semaphore)
│   ├── pipeline.py                   # DeepResearchPipeline + SingleAgentReActBaseline
│   ├── schemas.py                    # Pydantic data contracts
│   └── search.py                     # LocalBM25, Wikipedia (extracts), arXiv, MultiSource, Tavily
├── 📁 tests/                         # 11 offline unit tests
├── .env.example
├── .gitignore
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## 📄 License

Released under the [MIT License](LICENSE).
