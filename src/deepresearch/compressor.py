"""Three-level semantic context compressor with optional DashScope Reranker:
L1: Embedding/cosine coarse filter (+ optional cross-encoder rerank)
L2: TextRank sentence extraction
L3: Verbatim evidence quote preservation
"""

from __future__ import annotations

import re
import numpy as np

from deepresearch.embeddings import DashScopeReranker, EmbeddingProvider, HashingEmbedding, hash_embed
from deepresearch.schemas import Evidence

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+")


def _textrank_sentences(sentences: list[str], top_n: int = 5, damping: float = 0.85) -> list[str]:
    """Rank sentences using iterative TextRank over cosine similarity graph."""
    if len(sentences) <= top_n:
        return sentences
    vecs = np.stack([hash_embed(s) for s in sentences])
    sim = vecs @ vecs.T
    np.fill_diagonal(sim, 0.0)
    row_sums = sim.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0] = 1.0
    trans = sim / row_sums

    n = len(sentences)
    scores = np.ones(n, dtype=np.float32) / n
    for _ in range(15):
        scores = (1 - damping) / n + damping * (trans.T @ scores)

    top_indices = sorted(np.argsort(scores)[-top_n:].tolist())
    return [sentences[i] for i in top_indices]


class ContextCompressor:
    """Compresses retrieved evidences into a bounded prompt context without losing quotes."""

    def __init__(
        self,
        l1_top_k: int = 8,
        l2_top_sentences: int = 5,
        max_context_chars: int = 6000,
        enabled: bool = True,
        embedder: EmbeddingProvider | None = None,
        reranker: DashScopeReranker | None = None,
    ) -> None:
        self.l1_top_k = l1_top_k
        self.l2_top_sentences = l2_top_sentences
        self.max_context_chars = max_context_chars
        self.enabled = enabled
        self.embedder: EmbeddingProvider = embedder or HashingEmbedding()
        self.reranker = reranker

    def compress(self, query: str, evidences: list[Evidence]) -> str:
        """Apply L1 -> L2 -> L3 compression (or raw passthrough if disabled)."""
        if not evidences:
            return ""

        if not self.enabled:
            raw_blocks = [
                f"[{ev.evidence_id}] {ev.title} ({ev.normalized_url})\n  Content: {ev.snippet}"
                for ev in evidences
            ]
            return "\n\n".join(raw_blocks)[: self.max_context_chars]

        # L1: Coarse semantic filtering against query using batched embeddings
        all_vecs = self.embedder.embed_batch([query] + [f"{e.title} {e.snippet}" for e in evidences])
        q_vec = all_vecs[0]
        ev_vecs = all_vecs[1:]
        scored = [
            (e, float(np.dot(q_vec, v)) if v.shape == q_vec.shape else 0.0)
            for e, v in zip(evidences, ev_vecs)
        ]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        ranked = [e for e, _ in scored[: max(self.l1_top_k, 1)]]

        # Optional Cross-Encoder Rerank on L1 candidates
        if self.reranker is not None and len(ranked) > 1:
            docs = [f"{e.title}. {e.snippet}" for e in ranked]
            indices = self.reranker.rerank(query, docs, top_n=self.l1_top_k)
            ranked = [ranked[i] for i in indices]

        blocks: list[str] = []
        total_chars = 0

        for ev in ranked:
            # L2: TextRank fine sentence selection on snippet
            raw_sents = [s.strip() for s in _SENT_SPLIT_RE.split(ev.snippet) if s.strip()]
            selected_sents = _textrank_sentences(raw_sents, top_n=self.l2_top_sentences)
            compressed_body = " ".join(selected_sents)

            # L3: Verbatim quote preservation
            quote_part = f'\n  Quote: "{ev.quote}"' if ev.quote else ""
            block = (
                f"[{ev.evidence_id}] {ev.title} ({ev.normalized_url})\n"
                f"  Summary: {compressed_body}{quote_part}"
            )
            if total_chars + len(block) > self.max_context_chars and blocks:
                break
            blocks.append(block)
            total_chars += len(block)

        return "\n\n".join(blocks)
