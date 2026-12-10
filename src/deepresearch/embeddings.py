"""Embedding and Reranking providers (offline deterministic hashing + DashScope Qwen3.7 APIs)."""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol
import httpx
import numpy as np

_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u4e00-\u9fff]+")


def hash_embed(text: str, dim: int = 256) -> np.ndarray:
    """Deterministic feature-hashing embedding normalized to unit L2 norm."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return vec
    for tok in tokens:
        idx = int(hashlib.md5(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


class EmbeddingProvider(Protocol):
    def embed(self, text: str) -> np.ndarray:
        ...

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        ...


class HashingEmbedding:
    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> np.ndarray:
        return hash_embed(text, dim=self.dim)

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return [self.embed(t) for t in texts]


class DashScopeEmbedding:
    """OpenAI-compatible embedding client (e.g. qwen3.7-text-embedding-flash) with batching & cache."""

    def __init__(
        self,
        model: str = "qwen3.7-text-embedding-flash",
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key_env: str = "QWEN_API_KEY",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.model = model
        self.url = f"{base_url.rstrip('/')}/embeddings"
        self.api_key_env = api_key_env
        self.timeout = timeout_seconds
        self._cache: dict[str, np.ndarray] = {}
        self._client = httpx.Client(timeout=timeout_seconds)

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        if not texts:
            return []
        api_key = os.getenv(self.api_key_env, "")
        if not api_key:
            return [hash_embed(t) for t in texts]

        keys = [hashlib.md5(t.encode("utf-8")).hexdigest() for t in texts]
        missing_idx = [i for i, k in enumerate(keys) if k not in self._cache]
        if missing_idx:
            # DashScope allows up to 10-25 inputs per batch; chunk at 10 safely
            for start in range(0, len(missing_idx), 10):
                batch_idxs = missing_idx[start : start + 10]
                batch_inputs = [texts[i][:4000] for i in batch_idxs]
                try:
                    resp = self._client.post(
                        self.url,
                        headers={"Authorization": f"Bearer {api_key}"},
                        json={"model": self.model, "input": batch_inputs},
                    )
                    resp.raise_for_status()
                    data = resp.json()["data"]
                    for idx_in_batch, item in zip(batch_idxs, data):
                        vec = np.asarray(item["embedding"], dtype=np.float32)
                        norm = float(np.linalg.norm(vec))
                        if norm > 0:
                            vec /= norm
                        self._cache[keys[idx_in_batch]] = vec
                except Exception:
                    for idx_in_batch in batch_idxs:
                        self._cache[keys[idx_in_batch]] = hash_embed(texts[idx_in_batch])

        return [self._cache[k] for k in keys]


class DashScopeReranker:
    """Cross-encoder reranker (e.g. qwen3.7-text-rerank) with graceful passthrough fallback."""

    def __init__(
        self,
        model: str = "qwen3.7-text-rerank",
        api_key_env: str = "QWEN_API_KEY",
        timeout_seconds: float = 15.0,
    ) -> None:
        self.model = model
        self.url = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
        self.api_key_env = api_key_env
        self._client = httpx.Client(timeout=timeout_seconds)

    def rerank(self, query: str, documents: list[str], top_n: int) -> list[int]:
        """Return ordered indices of top_n documents."""
        if not documents:
            return []
        api_key = os.getenv(self.api_key_env, "")
        if not api_key or len(documents) <= 1:
            return list(range(min(top_n, len(documents))))
        try:
            resp = self._client.post(
                self.url,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": self.model,
                    "input": {"query": query[:1000], "documents": [d[:2000] for d in documents]},
                    "parameters": {"top_n": min(top_n, len(documents))},
                },
            )
            resp.raise_for_status()
            results = resp.json().get("output", {}).get("results", [])
            indices = [int(r["index"]) for r in results if 0 <= int(r["index"]) < len(documents)]
            return indices or list(range(min(top_n, len(documents))))
        except Exception:
            return list(range(min(top_n, len(documents))))
