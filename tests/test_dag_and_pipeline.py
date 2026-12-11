import asyncio
from pathlib import Path
import pytest

from deepresearch.agents.adversarial import AdversarialReviewAgent
from deepresearch.agents.verifier import VerifierAgent
from deepresearch.agents.writer import WriterAgent
from deepresearch.config import AppConfig, LLMConfig
from deepresearch.llm import MockLLMClient, OpenAICompatibleClient
from deepresearch.memory import SharedMemoryStore
from deepresearch.orchestrator import DAGOrchestrator
from deepresearch.pipeline import DeepResearchPipeline, SingleAgentReActBaseline, compute_markdown_diff
from deepresearch.schemas import Claim, Evidence, SubTask


def test_dag_cycle_detection():
    t1 = SubTask(task_id="T1", title="A", query="a", depends_on=["T2"])
    t2 = SubTask(task_id="T2", title="B", query="b", depends_on=["T1"])
    with pytest.raises(ValueError, match="Cycle detected"):
        DAGOrchestrator.validate_dag([t1, t2])


def test_verifier_and_blue_repair():
    mem = SharedMemoryStore(":memory:")
    mem.add_evidence(
        Evidence(
            evidence_id="E1",
            task_id="T1",
            url="https://example.org/1",
            normalized_url="https://example.org/1",
            title="DAG",
            snippet="DAG planning improves concurrency.",
            quote="DAG planning improves concurrency.",
        )
    )
    verifier = VerifierAgent(mem, min_support_rate=0.8)
    claims = [
        Claim(claim_id="C1", text="DAG planning improves concurrency.", evidence_ids=["E1"]),
        Claim(claim_id="C2", text="Hallucinated claim without any match.", evidence_ids=["E999"]),
    ]
    res = verifier.verify(claims)
    assert res.passed is False
    assert res.citation_support_rate == 0.5
    assert res.ungrounded_claim_ids == ["C2"]

    adv = AdversarialReviewAgent(MockLLMClient(), mem)
    findings, _, _, red_m = asyncio.run(adv.red_attack("DAG?", "report", claims))
    assert red_m == "mock-red"
    assert any(f.target_claim_id == "C2" for f in findings)
    repaired, _, _, blue_m = asyncio.run(adv.blue_repair("DAG?", claims, findings))
    assert blue_m == "mock-blue"
    res_after = verifier.verify(repaired)
    assert res_after.passed is True
    assert res_after.citation_support_rate == 1.0
    mem.close()


def test_heterogeneous_red_blue_tier_resolution(monkeypatch):
    monkeypatch.setenv("QWEN_API_KEY", "q-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-key")
    cfg = LLMConfig(
        provider="openai_compatible",
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key_env="QWEN_API_KEY",
        strong_model="qwen-plus-latest",
        fast_model="qwen-flash",
        red_model="deepseek-chat",
        red_base_url="https://api.deepseek.com/v1",
        red_api_key_env="DEEPSEEK_API_KEY",
        blue_model="qwen-plus-latest",
        blue_base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        blue_api_key_env="QWEN_API_KEY",
    )
    client = OpenAICompatibleClient(cfg)
    assert client._resolve_tier("strong") == ("qwen-plus-latest", "https://dashscope.aliyuncs.com/compatible-mode/v1", "q-key")
    assert client._resolve_tier("fast") == ("qwen-flash", "https://dashscope.aliyuncs.com/compatible-mode/v1", "q-key")
    assert client._resolve_tier("red") == ("deepseek-chat", "https://api.deepseek.com/v1", "ds-key")
    assert client._resolve_tier("blue") == ("qwen-plus-latest", "https://dashscope.aliyuncs.com/compatible-mode/v1", "q-key")


def test_end_to_end_pipeline_offline():
    root = Path(__file__).resolve().parents[1]
    cfg = AppConfig()
    cfg.search.corpus_path = str(root / "data" / "sample_corpus.jsonl")
    mem = SharedMemoryStore(":memory:")
    pipeline = DeepResearchPipeline(config=cfg, memory=mem)
    try:
        report = asyncio.run(
            pipeline.run("How does DAG planning with Semaphore concurrency improve DeepResearch?")
        )
    finally:
        mem.close()
    assert report.verification.passed is True
    assert report.verification.citation_support_rate == 1.0
    assert len(report.evidences) >= 1
    assert len(report.claims) >= 1
    assert "# DeepResearch Report" in report.markdown_report


def test_semantic_verifier_flags_false_citation():
    mem = SharedMemoryStore(":memory:")
    mem.add_evidence(
        Evidence(
            evidence_id="E1",
            task_id="T1",
            url="https://example.org/1",
            normalized_url="https://example.org/1",
            title="DAG",
            snippet="DAG planning uses Semaphore.",
            quote="DAG planning uses Semaphore.",
        )
    )
    verifier = VerifierAgent(mem, min_support_rate=0.8, llm=MockLLMClient())
    claims = [
        Claim(claim_id="C1", text="DAG planning uses Semaphore.", evidence_ids=["E1"]),
        Claim(claim_id="C2", text="UNSUPPORTED_SEMANTIC claim citing valid ID.", evidence_ids=["E1"]),
    ]
    res, _, _ = asyncio.run(verifier.verify_semantic(claims))
    assert res.passed is False
    assert res.ungrounded_claim_ids == ["C2"]
    assert claims[1].semantic_verified is False
    mem.close()


def test_writer_fallback_extract_polish_diff_and_react_baseline():
    extracted = WriterAgent.extract_claims_from_markdown(
        "# Title\n\nDAG planning improves throughput [E1].\nRed-Blue review cuts errors [E2]."
    )
    assert len(extracted) == 2
    assert extracted[0].evidence_ids == ["E1"]

    diff = compute_markdown_diff("# Title\nLine A", "# Title\nLine B")
    assert "-Line A" in diff and "+Line B" in diff

    root = Path(__file__).resolve().parents[1]
    cfg = AppConfig()
    cfg.search.corpus_path = str(root / "data" / "sample_corpus.jsonl")
    react = SingleAgentReActBaseline(config=cfg)
    try:
        rep = asyncio.run(react.run("How does DAG planning improve efficiency?"))
    finally:
        react.memory.close()
    assert rep.verification.passed is True
    assert len(rep.evidences) >= 1
