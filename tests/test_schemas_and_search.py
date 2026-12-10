import asyncio
from pathlib import Path
from deepresearch.search import ArxivSearch, LocalBM25Search, normalize_url


def test_normalize_url_strips_tracking_and_www():
    u1 = normalize_url("HTTPS://www.Example.org/dag-planning/?utm_source=x&b=2&a=1#sec")
    u2 = normalize_url("https://example.org/dag-planning?a=1&b=2")
    assert u1 == u2
    assert u1 == "https://example.org/dag-planning?a=1&b=2"


def test_local_bm25_search_returns_ranked_evidences():
    corpus = Path(__file__).resolve().parents[1] / "data" / "sample_corpus.jsonl"
    backend = LocalBM25Search(corpus)
    results = asyncio.run(backend.search("DAG planning asyncio Semaphore", task_id="T1", top_k=2))
    assert len(results) >= 1
    assert "DAG" in results[0].title or "DAG" in results[0].snippet
    assert results[0].normalized_url.startswith("https://")


def test_arxiv_atom_parser():
    xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <id>http://arxiv.org/abs/2501.00001v1</id>
        <title>Test Paper on Agentic RL</title>
        <summary>We study multi-turn tool-use reinforcement learning.</summary>
      </entry>
    </feed>"""
    evs = ArxivSearch.parse_atom(xml, task_id="T1")
    assert len(evs) == 1
    assert evs[0].evidence_id == "A1"
    assert evs[0].title == "Test Paper on Agentic RL"
    assert "arxiv.org/abs/2501.00001v1" in evs[0].normalized_url
