# System Architecture: DeepResearch Multi-Agent

## 1. End-to-End Pipeline

```mermaid
flowchart TD
    Q[User Research Question] --> P[PlannerAgent: DAG Decomposition]
    P --> O[DAGOrchestrator: Kahn Cycle Check + Wave Execution]
    O -->|asyncio.gather + Semaphore| R[Parallel ResearcherAgents]
    R --> S1[WikipediaSearch prop=extracts]
    R --> S2[ArxivSearch]
    R --> S3[LocalBM25 / Tavily]
    S1 & S2 & S3 --> M[(SharedMemoryStore: SQLite + Embedding Dedup)]
    M --> C[ContextCompressor: L1 Embedding/Rerank -> L2 TextRank -> L3 Quote]
    C --> W[WriterAgent: Structured Markdown + Claims]
    W --> V{VerifierAgent: Structural + Semantic NLI Gate}
    V -->|Support Rate < Threshold| RW[Targeted Re-search Rework]
    RW --> M
    V -->|Pass| RB[AdversarialReviewAgent: Red Attack -> Blue Repair]
    RB --> PL[WriterAgent.polish: Prose Preservation + References]
    PL --> F[Final ResearchReport + Before/After Diff + JSON Trace]
```

## 2. Key Architectural Decisions

1. **Why DAG Topological Execution instead of Sequential Chains?**
   - Independent research sub-tasks (`depends_on=[]`) execute concurrently via `asyncio.gather` bounded by `asyncio.Semaphore(max_concurrency)`.
   - Synthesis sub-tasks wait for upstream dependencies and consume compressed upstream summaries.
   - Kahn's algorithm validates acyclicity before execution; per-task and global `asyncio.wait_for` timeouts allow graceful degradation.

2. **Why Shared SQLite + Vector Memory with Polarity Conflict Detection?**
   - `normalize_url` canonicalizes links (`www.` / `utm_*` stripping), while `DashScopeEmbedding` (`qwen3.7-text-embedding-flash`, with deterministic `HashingEmbedding` offline fallback) computes cosine similarity.
   - Deduplication (`>= 0.85`) runs **after** polarity/negation conflict detection (`>= 0.45`) so contradictory evidences are surfaced rather than silently dropped.
   - Session isolation is enforced via `memory.clear()` on per-query CLI/Web UI runs.

3. **Three-Level Semantic Context Compression + Reranking**
   - **L1 (Coarse Filtering + Cross-Encoder Rerank)**: Batched embedding similarity followed by optional `DashScopeReranker` (`qwen3.7-text-rerank`).
   - **L2 (TextRank Extraction)**: Builds an intra-snippet sentence similarity graph over rich Wikipedia `prop=extracts` paragraphs and arXiv abstracts to retain key sentences.
   - **L3 (Verbatim Quote Preservation)**: Preserves exact `quote` spans alongside normalized URLs for strict grounding.

4. **Structural + Semantic NLI Claim–Evidence Gate & Red-Blue Repair**
   - `VerifierAgent` checks both ID existence in `SharedMemoryStore` and LLM semantic entailment (`verify_semantic`) to catch pseudo-citations where a URL exists but does not support the claim.
   - `AdversarialReviewAgent` runs Red-Blue loops with oscillation detection, then calls `WriterAgent.polish` (12,000-char context + deterministic `## References`) and records `red_blue_diff` (`difflib.unified_diff`) for before/after inspection.
