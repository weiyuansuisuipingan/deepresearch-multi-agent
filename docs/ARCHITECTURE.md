# System Architecture: DeepResearch Multi-Agent

## 1. End-to-End Pipeline

```mermaid
flowchart TD
    Q[User Research Question] --> P[PlannerAgent: Cross-Lingual DAG Decomposition]
    P --> O[DAGOrchestrator: Kahn Cycle Check + Wave Execution]
    O -->|asyncio.gather + Semaphore| R[Parallel ResearcherAgents]
    R --> S1[WikipediaSearch zh/en prop=extracts]
    R --> S2[ArxivSearch]
    R --> S3[LocalBM25 / Tavily]
    S1 & S2 & S3 --> M[(SharedMemoryStore: SQLite + Embedding Dedup)]
    M --> C[ContextCompressor: L1 Embedding/Rerank -> L2 TextRank -> L3 Quote]
    C --> W[WriterAgent: Language-Matched Markdown + Claims]
    W --> V{VerifierAgent: Structural + Semantic NLI Gate}
    V -->|Support Rate < Threshold| RW[Targeted Re-search Rework]
    RW --> M
    V -->|Pass| RB["Heterogeneous Red-Blue Loop: Red(red tier) -> Blue(blue tier)"]
    RB --> PL[WriterAgent.polish: Prose Preservation + References]
    PL --> F[Final ResearchReport + Before/After Diff + SSE Stream]
```

## 2. Key Architectural Decisions

1. **Cross-Lingual DAG Planning & Wave Execution**
   - `PlannerAgent` keeps `research_goal` and `title` in the user's language (e.g., Chinese for Chinese queries) while generating concise 3–7 word English search keywords in `query` so `en.wikipedia.org` and `arXiv` retrieve high-precision hits. `WikipediaSearch` also auto-routes queries containing CJK characters to `zh.wikipedia.org`.
   - Kahn's algorithm validates acyclicity before execution; independent sub-tasks execute concurrently via `asyncio.gather` + `asyncio.Semaphore` with per-task and global timeout degradation.

2. **Why Shared SQLite + Vector Memory with Polarity Conflict Detection?**
   - `normalize_url` canonicalizes links (`www.` / `utm_*` stripping), while `DashScopeEmbedding` (`qwen3.7-text-embedding-flash`, with deterministic `HashingEmbedding` offline fallback) computes cosine similarity.
   - Deduplication (`>= 0.85`) runs **after** polarity/negation conflict detection (`>= 0.45`) so contradictory evidences are surfaced rather than silently dropped.
   - Session isolation is enforced via `memory.clear()` on per-query CLI/Web UI runs.

3. **Three-Level Semantic Context Compression + Reranking**
   - **L1 (Coarse Filtering + Cross-Encoder Rerank)**: Batched embedding similarity followed by optional `DashScopeReranker` (`qwen3.7-text-rerank`).
   - **L2 (TextRank Extraction)**: Builds an intra-snippet sentence similarity graph over rich Wikipedia `prop=extracts` paragraphs and arXiv abstracts.
   - **L3 (Verbatim Quote Preservation)**: Preserves exact `quote` spans alongside normalized URLs for strict grounding.

4. **Heterogeneous Cross-Family Red-Blue Review & Evidence-Constrained Repair**
   - `LLMConfig` exposes independent `strong`, `fast`, `red`, and `blue` tiers (e.g., `deepseek-chat` for Red critique vs `qwen-plus-latest` for Blue revision in `configs/heterogeneous_adversarial.yaml`) to avoid same-model blind spots.
   - Blue Agent repairs are strictly filtered against `SharedMemoryStore` so no ungrounded citations can be introduced during revision, followed by `WriterAgent.polish` and unified `red_blue_diff` generation.

5. **Real-Time SSE Streaming Workbench (`scripts/serve_ui.py`)**
   - `DeepResearchPipeline.run(..., on_event=...)` emits live `stage`, `plan_ready`, `task_update`, `rework`, `red_blue_done`, and `complete` events over FastAPI `StreamingResponse` (with 10s keepalive heartbeats) for live browser visualization.
