"""Search backends (Local BM25, Tavily, Serper) and URL normalization."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Protocol
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
import httpx

from deepresearch.schemas import Evidence

_TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid"}
_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u4e00-\u9fff]+")


def normalize_url(url: str) -> str:
    """Normalize URL by lowercasing scheme/host, stripping fragments and tracking params."""
    parsed = urlparse(url.strip())
    scheme = (parsed.scheme or "https").lower()
    netloc = parsed.netloc.lower()
    if netloc.startswith("www."):
        netloc = netloc[4:]
    path = parsed.path.rstrip("/") or "/"
    filtered_query = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if k.lower() not in _TRACKING_PARAMS
    ]
    query = urlencode(sorted(filtered_query))
    return urlunparse((scheme, netloc, path, "", query, ""))


class SearchBackend(Protocol):
    async def search(self, query: str, task_id: str, top_k: int = 4) -> list[Evidence]:
        ...


class LocalBM25Search:
    """Zero-dependency offline BM25 search over a JSONL corpus."""

    def __init__(self, corpus_path: str | Path) -> None:
        self.docs: list[dict] = []
        path = Path(corpus_path)
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.docs.append(json.loads(line))
        self._doc_tokens = [_TOKEN_RE.findall(f"{d.get('title', '')} {d.get('text', '')}".lower()) for d in self.docs]
        self._avgdl = (sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens)) if self._doc_tokens else 1.0
        self._df: dict[str, int] = {}
        for toks in self._doc_tokens:
            for tok in set(toks):
                self._df[tok] = self._df.get(tok, 0) + 1
        self._counter = 0

    def _bm25_score(self, q_tokens: list[str], doc_idx: int, k1: float = 1.5, b: float = 0.75) -> float:
        doc_toks = self._doc_tokens[doc_idx]
        if not doc_toks:
            return 0.0
        tf_map: dict[str, int] = {}
        for t in doc_toks:
            tf_map[t] = tf_map.get(t, 0) + 1
        n_docs = len(self.docs)
        score = 0.0
        dl = len(doc_toks)
        for q in q_tokens:
            tf = tf_map.get(q, 0)
            if tf == 0:
                continue
            df = self._df.get(q, 0)
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            denom = tf + k1 * (1.0 - b + b * dl / self._avgdl)
            score += idf * (tf * (k1 + 1.0)) / denom
        return score

    async def search(self, query: str, task_id: str, top_k: int = 4) -> list[Evidence]:
        q_tokens = _TOKEN_RE.findall(query.lower())
        scored = [
            (idx, self._bm25_score(q_tokens, idx))
            for idx in range(len(self.docs))
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        results: list[Evidence] = []
        for idx, sc in scored[:top_k]:
            if sc <= 0 and results:
                continue
            doc = self.docs[idx]
            self._counter += 1
            url = doc.get("url", f"https://local.corpus/{doc.get('id', idx)}")
            text = doc.get("text", "")
            quote = text[:220].strip()
            results.append(
                Evidence(
                    evidence_id=f"E{self._counter}",
                    task_id=task_id,
                    url=url,
                    normalized_url=normalize_url(url),
                    title=doc.get("title", f"Doc {idx}"),
                    snippet=text,
                    quote=quote,
                    score=round(sc, 4),
                )
            )
        return results


class WikipediaSearch:
    """Zero-key live Wikipedia MediaWiki API search backend with full intro extracts & zh/en auto-routing."""

    def __init__(self, timeout_seconds: float = 15.0, lang: str = "en", fetch_extracts: bool = True) -> None:
        self.timeout = timeout_seconds
        self.lang = lang
        self.fetch_extracts = fetch_extracts
        self._counter = 0

    async def search(self, query: str, task_id: str, top_k: int = 4) -> list[Evidence]:
        has_zh = bool(re.search(r"[\u4e00-\u9fff]", query))
        lang = "zh" if has_zh else self.lang
        clean_q = re.sub(r"[?？!！。，、；：()（）]+", " ", query).strip()
        api_url = f"https://{lang}.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "list": "search",
            "srsearch": clean_q or query,
            "srlimit": top_k,
            "format": "json",
            "utf8": 1,
        }
        headers = {"User-Agent": "DeepResearchMultiAgent/0.1"}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(api_url, params=params, headers=headers)
            resp.raise_for_status()
            data = resp.json()

            items = data.get("query", {}).get("search", [])
            extracts_by_title: dict[str, str] = {}
            if self.fetch_extracts and items:
                titles = "|".join(item.get("title", "") for item in items if item.get("title"))
                if titles:
                    try:
                        ext_resp = await client.get(
                            api_url,
                            params={
                                "action": "query",
                                "prop": "extracts",
                                "exintro": 1,
                                "explaintext": 1,
                                "exsentences": 6,
                                "titles": titles,
                                "format": "json",
                                "utf8": 1,
                            },
                            headers=headers,
                        )
                        if ext_resp.status_code == 200:
                            pages = ext_resp.json().get("query", {}).get("pages", {})
                            for page in pages.values():
                                t = page.get("title", "")
                                ex = (page.get("extract") or "").strip()
                                if t and ex:
                                    extracts_by_title[t] = ex
                    except Exception:
                        pass

        results: list[Evidence] = []
        for idx, item in enumerate(items, start=1):
            self._counter += 1
            title = item.get("title", "Wikipedia")
            page_url = f"https://{lang}.wikipedia.org/wiki/{title.replace(' ', '_')}"
            raw_snippet = re.sub(r"<[^>]+>", "", item.get("snippet", "")).strip()
            rich_text = extracts_by_title.get(title) or raw_snippet
            results.append(
                Evidence(
                    evidence_id=f"E{self._counter}",
                    task_id=task_id,
                    url=page_url,
                    normalized_url=normalize_url(page_url),
                    title=title,
                    snippet=rich_text,
                    quote=rich_text[:280],
                    score=round(1.0 / idx, 4),
                )
            )
        return results


class ArxivSearch:
    """Zero-key async arXiv Atom API search backend for academic papers."""

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self.timeout = timeout_seconds
        self._counter = 0

    @staticmethod
    def parse_atom(xml_text: str, task_id: str, start_idx: int = 1) -> list[Evidence]:
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        root = ET.fromstring(xml_text)
        results: list[Evidence] = []
        for offset, entry in enumerate(root.findall("atom:entry", ns)):
            eid_num = start_idx + offset
            title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
            summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
            url = (entry.findtext("atom:id", "", ns) or "").strip()
            if not url or not summary:
                continue
            results.append(
                Evidence(
                    evidence_id=f"A{eid_num}",
                    task_id=task_id,
                    url=url,
                    normalized_url=normalize_url(url),
                    title=title or "arXiv Paper",
                    snippet=summary,
                    quote=summary[:220],
                    score=round(1.0 / (offset + 1), 4),
                )
            )
        return results

    async def search(self, query: str, task_id: str, top_k: int = 3) -> list[Evidence]:
        # Strip punctuation and non-ASCII terms so arXiv boolean query parser stays clean
        ascii_terms = re.findall(r"[A-Za-z0-9\-]+", query)
        if not ascii_terms:
            return []
        clean_q = " ".join(ascii_terms[:8])
        url = "https://export.arxiv.org/api/query"
        params = {"search_query": f"all:{clean_q}", "start": 0, "max_results": top_k}
        headers = {"User-Agent": "DeepResearchMultiAgent/0.1"}
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.get(url, params=params, headers=headers)
            resp.raise_for_status()
        evs = self.parse_atom(resp.text, task_id=task_id, start_idx=self._counter + 1)
        self._counter += len(evs)
        return evs


class MultiSourceSearch:
    """Concurrent multi-source search combining Wikipedia and arXiv with graceful fallback."""

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self.wiki = WikipediaSearch(timeout_seconds=timeout_seconds)
        self.arxiv = ArxivSearch(timeout_seconds=timeout_seconds)
        self._counter = 0

    async def search(self, query: str, task_id: str, top_k: int = 4) -> list[Evidence]:
        per_source = max(1, (top_k + 1) // 2)
        wiki_res, arxiv_res = await asyncio.gather(
            self.wiki.search(query, task_id=task_id, top_k=per_source),
            self.arxiv.search(query, task_id=task_id, top_k=per_source),
            return_exceptions=True,
        )
        combined: list[Evidence] = []
        for res in (wiki_res, arxiv_res):
            if isinstance(res, list):
                combined.extend(res)
        # Re-assign globally unique sequential evidence IDs
        for ev in combined[:top_k]:
            self._counter += 1
            ev.evidence_id = f"E{self._counter}"
        return combined[:top_k]


class TavilySearch:
    """Async Tavily web search backend."""

    def __init__(self, timeout_seconds: float = 15.0) -> None:
        self.api_key = os.getenv("TAVILY_API_KEY", "")
        self.timeout = timeout_seconds
        self._counter = 0

    async def search(self, query: str, task_id: str, top_k: int = 4) -> list[Evidence]:
        if not self.api_key:
            raise RuntimeError("TAVILY_API_KEY environment variable is not set.")
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                "https://api.tavily.com/search",
                json={"api_key": self.api_key, "query": query, "max_results": top_k},
            )
            resp.raise_for_status()
            data = resp.json()
        results: list[Evidence] = []
        for item in data.get("results", []):
            self._counter += 1
            url = item.get("url", "")
            content = item.get("content", "")
            results.append(
                Evidence(
                    evidence_id=f"E{self._counter}",
                    task_id=task_id,
                    url=url,
                    normalized_url=normalize_url(url),
                    title=item.get("title", "Web Result"),
                    snippet=content,
                    quote=content[:220].strip(),
                    score=float(item.get("score", 0.0)),
                )
            )
        return results
