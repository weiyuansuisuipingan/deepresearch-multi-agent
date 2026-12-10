"""Shared SQLite + NumPy vector memory store with deduplication and contradiction checks."""

from __future__ import annotations

import sqlite3
from pathlib import Path
import numpy as np

from deepresearch.embeddings import EmbeddingProvider, HashingEmbedding, hash_embed
from deepresearch.schemas import Evidence

_NEGATION_MARKERS = ("not ", "never ", "no ", "false", "incorrect", "不", "没有", "并非", "错误")


def _text_to_vec(text: str, dim: int = 256) -> np.ndarray:
    """Backward-compatible deterministic vector helper."""
    return hash_embed(text, dim=dim)


class SharedMemoryStore:
    """Thread/async-safe SQLite + NumPy evidence store shared across research agents."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        dedup_threshold: float = 0.85,
        embedder: EmbeddingProvider | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.dedup_threshold = dedup_threshold
        self.embedder: EmbeddingProvider = embedder or HashingEmbedding()
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()
        self._vectors: list[tuple[str, np.ndarray]] = []
        self._load_vectors()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evidences (
                evidence_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                url TEXT NOT NULL,
                normalized_url TEXT NOT NULL,
                title TEXT NOT NULL,
                snippet TEXT NOT NULL,
                quote TEXT NOT NULL,
                score REAL NOT NULL,
                retrieved_at TEXT NOT NULL,
                embedding BLOB NOT NULL
            )
            """
        )
        self._conn.commit()

    def _load_vectors(self) -> None:
        cur = self._conn.execute("SELECT evidence_id, embedding FROM evidences")
        self._vectors = [
            (row[0], np.frombuffer(row[1], dtype=np.float32).copy())
            for row in cur.fetchall()
        ]

    def close(self) -> None:
        self._conn.close()

    def clear(self) -> None:
        """Clear all stored evidences and cached vectors for a fresh research session."""
        self._conn.execute("DELETE FROM evidences")
        self._conn.commit()
        self._vectors.clear()

    def add_evidence(self, ev: Evidence) -> tuple[bool, str | None]:
        """Add evidence if not duplicate. Returns (inserted, conflict_note)."""
        cur = self._conn.execute(
            "SELECT evidence_id FROM evidences WHERE normalized_url = ? AND snippet = ?",
            (ev.normalized_url, ev.snippet),
        )
        if cur.fetchone() is not None:
            return False, None

        vec = self.embedder.embed(f"{ev.title} {ev.snippet}")
        conflict_note: str | None = None

        for existing_id, existing_vec in self._vectors:
            if existing_vec.shape != vec.shape:
                continue
            sim = float(np.dot(vec, existing_vec))
            if sim >= 0.45:
                existing = self.get_by_id(existing_id)
                if existing and self._has_polarity_conflict(existing.snippet, ev.snippet):
                    conflict_note = (
                        f"Potential contradiction between {existing_id} and {ev.evidence_id}"
                    )
                    continue
            if sim >= self.dedup_threshold:
                return False, None

        self._conn.execute(
            """
            INSERT OR REPLACE INTO evidences
            (evidence_id, task_id, url, normalized_url, title, snippet, quote, score, retrieved_at, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ev.evidence_id,
                ev.task_id,
                ev.url,
                ev.normalized_url,
                ev.title,
                ev.snippet,
                ev.quote,
                ev.score,
                ev.retrieved_at,
                vec.tobytes(),
            ),
        )
        self._conn.commit()
        self._vectors.append((ev.evidence_id, vec))
        return True, conflict_note

    @staticmethod
    def _has_polarity_conflict(text_a: str, text_b: str) -> bool:
        a_neg = any(m in text_a.lower() for m in _NEGATION_MARKERS)
        b_neg = any(m in text_b.lower() for m in _NEGATION_MARKERS)
        return a_neg != b_neg

    def get_by_id(self, evidence_id: str) -> Evidence | None:
        cur = self._conn.execute(
            """
            SELECT evidence_id, task_id, url, normalized_url, title, snippet, quote, score, retrieved_at
            FROM evidences WHERE evidence_id = ?
            """,
            (evidence_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        return Evidence(
            evidence_id=row[0],
            task_id=row[1],
            url=row[2],
            normalized_url=row[3],
            title=row[4],
            snippet=row[5],
            quote=row[6],
            score=row[7],
            retrieved_at=row[8],
        )

    def list_all(self) -> list[Evidence]:
        cur = self._conn.execute(
            """
            SELECT evidence_id, task_id, url, normalized_url, title, snippet, quote, score, retrieved_at
            FROM evidences ORDER BY evidence_id
            """
        )
        return [
            Evidence(
                evidence_id=r[0],
                task_id=r[1],
                url=r[2],
                normalized_url=r[3],
                title=r[4],
                snippet=r[5],
                quote=r[6],
                score=r[7],
                retrieved_at=r[8],
            )
            for r in cur.fetchall()
        ]

    def query_similar(self, query: str, top_k: int = 5) -> list[Evidence]:
        """Retrieve top-k evidences most similar to query via cosine similarity."""
        if not self._vectors:
            return []
        q_vec = self.embedder.embed(query)
        scored = [
            (eid, float(np.dot(q_vec, vec)))
            for eid, vec in self._vectors
            if vec.shape == q_vec.shape
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        results: list[Evidence] = []
        for eid, _ in scored[:top_k]:
            ev = self.get_by_id(eid)
            if ev is not None:
                results.append(ev)
        return results
