from deepresearch.compressor import ContextCompressor
from deepresearch.memory import SharedMemoryStore
from deepresearch.schemas import Evidence


def _make_ev(eid: str, url: str, snippet: str, quote: str = "") -> Evidence:
    return Evidence(
        evidence_id=eid,
        task_id="T1",
        url=url,
        normalized_url=url,
        title=f"Title {eid}",
        snippet=snippet,
        quote=quote or snippet[:60],
        score=1.0,
    )


def test_memory_dedup_and_conflict():
    mem = SharedMemoryStore(":memory:", dedup_threshold=0.85)
    ev1 = _make_ev("E1", "https://a.com/1", "DAG planning uses asynciogather and Semaphore for concurrency.")
    ev2 = _make_ev("E2", "https://a.com/1", "DAG planning uses asynciogather and Semaphore for concurrency.")
    ev3 = _make_ev("E3", "https://b.com/2", "DAG planning does not use asynciogather for concurrency.")

    ok1, c1 = mem.add_evidence(ev1)
    ok2, c2 = mem.add_evidence(ev2)
    ok3, c3 = mem.add_evidence(ev3)

    assert ok1 is True and c1 is None
    assert ok2 is False and c2 is None
    assert ok3 is True
    assert c3 is not None and "contradiction" in c3.lower()

    mem.clear()
    assert mem.list_all() == []
    mem.close()


def test_three_level_compressor_preserves_quote_and_budget():
    comp = ContextCompressor(l1_top_k=2, l2_top_sentences=2, max_context_chars=500)
    evs = [
        _make_ev(
            "E1",
            "https://a.com/1",
            "First sentence about DAG. Second sentence about Semaphore. Third sentence about unrelated topic.",
            quote="Exact verbatim quote from E1.",
        ),
        _make_ev("E2", "https://a.com/2", "Another relevant evidence about DAG concurrency."),
    ]
    out = comp.compress("DAG Semaphore", evs)
    assert "[E1]" in out
    assert "Exact verbatim quote from E1." in out
    assert len(out) <= 500
