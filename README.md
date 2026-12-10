# DeepResearch-Multi-Agent

**English** | [简体中文](README_ZH.md)

**Verifiable, Self-Correcting Multi-Agent Deep Research System with DAG Execution, 3-Level Context Compression, and Red-Blue Adversarial Review**

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![Tests: 10 Passed](https://img.shields.io/badge/Tests-10%2F10%20Passed-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

`DeepResearch-Multi-Agent` is a lightweight, reproducible multi-agent research framework. It orchestrates **DAG Topological Planning → Bounded Concurrent Multi-Source Retrieval → Shared Vector Memory → 3-Level Semantic Compression → Structural + Semantic NLI Citation Gate → Red-Blue Adversarial Review & Prose Polish**, and includes a 4-way ablation evaluation harness, an offline deterministic mock mode, and an interactive FastAPI workbench.

---

## Key Features

- **DAG Topological Async Orchestration (`src/deepresearch/orchestrator.py`)**
  - Kahn's algorithm cycle detection before execution.
  - Wave-based parallel execution via `asyncio.gather` + `asyncio.Semaphore` concurrency throttling, per-task timeouts, and global timeout graceful degradation.
- **Multi-Source Concurrent Retrieval (`src/deepresearch/search.py`)**
  - `MultiSourceSearch` runs live `WikipediaSearch` (with batched `prop=extracts` intro paragraphs) and `ArxivSearch` (Atom academic abstracts) concurrently.
  - Includes zero-dependency offline `LocalBM25Search`, optional `TavilySearch`, and canonical URL normalization (`normalize_url`).
- **Shared SQLite + Vector Memory with Conflict Detection (`src/deepresearch/memory.py`, `embeddings.py`)**
  - Supports batched `DashScopeEmbedding` (`qwen3.7-text-embedding-flash`) with deterministic `HashingEmbedding` offline fallback.
  - Runs polarity/negation conflict detection (`>= 0.45` cosine similarity) **before** deduplication (`>= 0.85`) so contradictory sources are preserved rather than silently dropped, with per-session isolation (`clear()`).
- **3-Level Semantic Context Compression + Rerank (`src/deepresearch/compressor.py`)**
  - **L1**: Batched embedding similarity filter + optional `DashScopeReranker` (`qwen3.7-text-rerank`).
  - **L2**: Iterative TextRank sentence extraction.
  - **L3**: Verbatim `quote` preservation alongside normalized URLs.
- **Two-Stage Citation Gate & Red-Blue Adversarial Loop (`src/deepresearch/agents/`)**
  - `VerifierAgent`: Structural ID check + LLM Semantic NLI Entailment (`verify_semantic`) to catch pseudo-citations, triggering targeted re-search on failure.
  - `AdversarialReviewAgent` + `WriterAgent.polish`: Red Agent audits ungrounded/weak claims; Blue Agent repairs (`ADD`/`DELETE`/`MODIFY`/`VERIFY`) with oscillation detection; `polish` preserves multi-section prose and `## References` while emitting a unified `red_blue_diff`.
- **4-Way Ablation Harness & FastAPI Workbench (`scripts/evaluate.py`, `scripts/serve_ui.py`)**
  - Compares `react_baseline`, `dag_no_compress`, `dag_no_red_blue`, and `full` with objective `concept_recall`, Bootstrap 95% CI, Cohen's *d*, and 5-dimension LLM-as-Judge.

---

## Architecture

```mermaid
flowchart LR
    Q["Research Question"] --> P["PlannerAgent (DAG)"]
    P --> O["DAGOrchestrator (asyncio + Semaphore)"]
    O --> R["MultiSourceSearch (Wiki + arXiv / BM25)"]
    R --> M[("SharedMemoryStore (SQLite + Vector)")]
    M --> C["3-Level Compressor (L1 Rerank -> L2 TextRank -> L3 Quote)"]
    C --> W["WriterAgent"]
    W --> V{"Verifier (Structural + Semantic NLI)"}
    V -->|"Fail"| RW["Targeted Re-search"]
    RW --> M
    V -->|"Pass"| RB["Red-Blue Adversarial Loop + Polish"]
    RB --> F["Markdown Report + Before/After Diff + JSON Trace"]
```

---

## Red-Blue Before / After Diff Showcase

On live multi-source research (`"How does Retrieval-Augmented Generation (RAG) reduce hallucinations in Large Language Models?"`), Red-Blue review caught **4** ungrounded/redundant items (`red_findings_before = 4 → red_findings_after = 0`) and achieved **`1.0` (`3/3`)** structural + semantic citation support:

```diff
--- before_red_blue.md
+++ after_red_blue.md
@@ -1,13 +1,12 @@
 ## Overview
-Retrieval-Augmented Generation (RAG) reduces hallucinations in Large Language Models (LLMs) by shifting the epistemic foundation of generation from internal parametric knowledge to external, verifiable evidence... However, this mitigation is not absolute and depends critically on retrieval quality, query formulation, and system design.
+Retrieval-Augmented Generation (RAG) reduces hallucinations in Large Language Models (LLMs) by shifting reliance from internal parametric knowledge to external evidence mediation...
 
 ## Core Mechanisms
-- **Generative Misinterpretation**: Even when relevant documents are retrieved, the LLM may misinterpret, overgeneralize, or fabricate content during generation...
+(Removed ungrounded claim lacking [E*] evidence)
 
 ## References
 - [E1] Blended RAG: Improving RAG Accuracy with Semantic Search and Hybrid Query-Based Retrievers (arXiv:2404.07220v2)
 - [E2] Optimizing Query Generation for Enhanced Document Retrieval in RAG (arXiv:2407.12325v1)
-- [E3] Glossary of artificial intelligence (Wikipedia)
```

---

## Empirical Ablation Results

### 1. Red-Blue Review Ablation (`n = 6` Questions, Structural Gate, Qwen + Wiki/arXiv)

| Arm | Citation Gate Pass Rate | Mean Support Rate | LLM-as-Judge (1–5) | Avg Tokens | Avg Latency (s) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `no_red_blue` | `0.8333` (5/6) | `0.8125` (`[0.479, 1.0]`) | `3.5167` | `15,073.5` | **`109.02`** |
| `full_red_blue` | **`1.0000` (6/6)** | **`1.0000`** (`[1.0, 1.0]`) | **`3.7033`** | **`14,254.3`** | `115.57` |

- **Effect Size (Support Rate)**: `Cohen's d = 0.661`

### 2. 4-Way Ablation (`n = 6`, Semantic NLI + Qwen3.7 Embedding/Rerank)

| Arm | Pass Rate | Mean Support Rate | Mean Concept Recall | Avg Evidences | Judge (1–5) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `react_baseline` | **`0.8333`** | **`0.8333`** | `0.7000` | `3.00` | `3.1600` |
| `dag_no_compress` | `0.3333` | `0.7500` | `0.9000` | **`11.33`** | **`4.1133`** |
| `dag_no_red_blue` | `0.0000` | `0.3958` | `0.8333` | `8.33` | `3.7333` |
| `full` | `0.3333` | `0.4000` | **`0.9333`** | `1.00` | `3.1433` |

- `full` improved objective `concept_recall` over `react_baseline` from `0.7000` to **`0.9333`** (`Cohen's d = 0.9579`).
- See [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md) for full per-arm metrics and root-cause analysis (including external arXiv/Wikipedia rate-limiting observed in later arms).

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run offline unit tests (10/10, zero API keys required)
python -m pytest -v

# 3. Run offline single-query demo + Before/After Diff
python scripts/run_research.py --question "How does DAG planning with Semaphore concurrency improve DeepResearch efficiency?" --show-diff

# 4. Run live LLM + Wikipedia/arXiv research (copy .env.example -> .env and fill your key)
cp .env.example .env
python scripts/run_research.py --config configs/qwen_hybrid.yaml --question "How does GRPO differ from PPO?" --show-diff

# 5. Launch FastAPI interactive workbench
python scripts/serve_ui.py --port 8000

# 6. Run 4-way ablation evaluation
python scripts/evaluate.py --config configs/qwen_hybrid.yaml --ablations react_baseline,dag_no_compress,dag_no_red_blue,full --limit 6 --judge
```

---

## Project Structure

```text
deepresearch-multi-agent-github/
├── configs/
│   ├── default.yaml             # Offline MockLLM + LocalBM25 config
│   ├── qwen_hybrid.yaml         # Qwen strong/fast + Qwen3.7 Embedding/Rerank + Wiki/arXiv
│   ├── deepseek_multi.yaml      # DeepSeek + Wiki/arXiv multi-source config
│   └── deepseek_wiki.yaml       # DeepSeek + Wikipedia config
├── data/
│   ├── sample_corpus.jsonl      # Offline BM25 test corpus
│   └── sample_eval.jsonl        # 20 LLM research questions with reference keywords
├── docs/
│   ├── ARCHITECTURE.md          # Architecture diagram & design trade-offs
│   ├── EXPERIMENT_REPORT.md     # Ablation metrics & failure analysis
│   └── RAG_REPORT_COMPARISON_ZH.md
├── scripts/
│   ├── run_research.py          # Single-query CLI with --show-diff
│   ├── evaluate.py              # 4-way ablation + Bootstrap CI + Cohen's d + Judge
│   └── serve_ui.py              # FastAPI interactive dashboard
├── src/deepresearch/
│   ├── agents/                  # planner, researcher, writer, verifier, adversarial
│   ├── compressor.py            # L1 Embedding/Rerank -> L2 TextRank -> L3 Quote
│   ├── config.py                # YAML + .env loader & Pydantic configs
│   ├── embeddings.py            # HashingEmbedding, DashScopeEmbedding, DashScopeReranker
│   ├── llm.py                   # OpenAICompatibleClient + MockLLMClient
│   ├── memory.py                # SharedMemoryStore (SQLite + NumPy dedup & conflict check)
│   ├── orchestrator.py          # DAGOrchestrator (Kahn cycle guard + Semaphore)
│   ├── pipeline.py              # DeepResearchPipeline + SingleAgentReActBaseline
│   ├── schemas.py               # Pydantic data contracts
│   └── search.py                # LocalBM25Search, WikipediaSearch, ArxivSearch, MultiSourceSearch, TavilySearch
├── tests/                       # 10 offline unit tests
├── .env.example
├── .gitignore
├── LICENSE
├── pyproject.toml
└── requirements.txt
```

## License

This project is released under the [MIT License](LICENSE).
