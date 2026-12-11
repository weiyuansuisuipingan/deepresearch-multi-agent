"""End-to-end DeepResearch Multi-Agent Pipeline and Single-Agent ReAct Baseline."""

from __future__ import annotations

import asyncio
import difflib
import time
from typing import Any, Callable

from deepresearch.agents.adversarial import AdversarialReviewAgent
from deepresearch.agents.planner import PlannerAgent
from deepresearch.agents.researcher import ResearcherAgent
from deepresearch.agents.verifier import VerifierAgent
from deepresearch.agents.writer import WriterAgent
from deepresearch.compressor import ContextCompressor
from deepresearch.config import AppConfig
from deepresearch.embeddings import (
    DashScopeEmbedding,
    DashScopeReranker,
    EmbeddingProvider,
    HashingEmbedding,
)
from deepresearch.llm import LLMClient, MockLLMClient, OpenAICompatibleClient
from deepresearch.memory import SharedMemoryStore
from deepresearch.orchestrator import DAGOrchestrator
from deepresearch.schemas import RedTeamFinding, ResearchReport, SubTask, TraceEvent
from deepresearch.search import (
    ArxivSearch,
    LocalBM25Search,
    MultiSourceSearch,
    SearchBackend,
    TavilySearch,
    WikipediaSearch,
)


def build_llm(config: AppConfig) -> LLMClient:
    if config.llm.provider == "openai_compatible":
        return OpenAICompatibleClient(config.llm)
    return MockLLMClient()


def build_search(config: AppConfig) -> SearchBackend:
    if config.search.backend == "tavily":
        return TavilySearch(timeout_seconds=config.search.timeout_seconds)
    if config.search.backend == "wikipedia":
        return WikipediaSearch(timeout_seconds=config.search.timeout_seconds)
    if config.search.backend == "arxiv":
        return ArxivSearch(timeout_seconds=config.search.timeout_seconds)
    if config.search.backend == "multi":
        return MultiSourceSearch(timeout_seconds=config.search.timeout_seconds)
    return LocalBM25Search(config.search.corpus_path)


def build_embedder(config: AppConfig) -> EmbeddingProvider:
    if config.retrieval.embedding_provider == "dashscope":
        return DashScopeEmbedding(
            model=config.retrieval.embedding_model,
            api_key_env=config.retrieval.api_key_env,
        )
    return HashingEmbedding()


def build_reranker(config: AppConfig) -> DashScopeReranker | None:
    if config.retrieval.rerank_provider == "dashscope":
        return DashScopeReranker(
            model=config.retrieval.rerank_model,
            api_key_env=config.retrieval.api_key_env,
        )
    return None


def compute_markdown_diff(before: str, after: str) -> str:
    """Compute readable unified diff between pre-review and post-review reports."""
    if before.strip() == after.strip():
        return ""
    return "\n".join(
        difflib.unified_diff(
            before.splitlines(),
            after.splitlines(),
            fromfile="before_red_blue.md",
            tofile="after_red_blue.md",
            lineterm="",
        )
    )


class DeepResearchPipeline:
    """Coordinates Draft/Planner -> DAG Researchers -> Writer -> Verifier <-> Red-Blue Review."""

    def __init__(
        self,
        config: AppConfig | None = None,
        llm: LLMClient | None = None,
        search_backend: SearchBackend | None = None,
        memory: SharedMemoryStore | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.llm = llm or build_llm(self.config)
        self.search_backend = search_backend or build_search(self.config)
        self.embedder = build_embedder(self.config)
        self.reranker = build_reranker(self.config)
        self.memory = memory or SharedMemoryStore(
            db_path=self.config.memory.db_path,
            dedup_threshold=self.config.memory.dedup_similarity_threshold,
            embedder=self.embedder,
        )
        self.compressor = ContextCompressor(
            l1_top_k=self.config.compressor.l1_top_k,
            l2_top_sentences=self.config.compressor.l2_top_sentences,
            max_context_chars=self.config.compressor.max_context_chars,
            enabled=self.config.compressor.enabled,
            embedder=self.embedder,
            reranker=self.reranker,
        )
        self.planner = PlannerAgent(self.llm)
        self.researcher = ResearcherAgent(
            self.llm,
            self.search_backend,
            self.memory,
            self.compressor,
            top_k=self.config.search.top_k,
        )
        self.orchestrator = DAGOrchestrator(
            self.researcher,
            max_concurrency=self.config.orchestrator.max_concurrency,
            task_timeout_seconds=self.config.orchestrator.task_timeout_seconds,
        )
        self.writer = WriterAgent(self.llm, self.compressor)
        self.verifier = VerifierAgent(
            self.memory,
            min_support_rate=self.config.orchestrator.min_citation_support_rate,
            llm=self.llm if self.config.orchestrator.enable_semantic_verify else None,
        )
        self.adversarial = AdversarialReviewAgent(self.llm, self.memory)

    async def _verify_claims(self, claims):
        if self.config.orchestrator.enable_semantic_verify:
            return await self.verifier.verify_semantic(claims)
        return self.verifier.verify(claims), 0, 0

    async def run(
        self,
        question: str,
        enable_red_blue: bool = True,
        verbose: bool = False,
        on_event: Callable[[dict[str, Any]], Any] | None = None,
    ) -> ResearchReport:
        t0 = time.perf_counter()
        traces: list[TraceEvent] = []
        total_p = 0
        total_c = 0

        def _emit(event: dict[str, Any]) -> None:
            if on_event is not None:
                try:
                    event.setdefault("elapsed", round(time.perf_counter() - t0, 2))
                    on_event(event)
                except Exception:
                    pass

        def _log(msg: str) -> None:
            if verbose:
                print(f"[{time.perf_counter() - t0:6.2f}s] {msg}", flush=True)

        # 1. Planner / DAG generation
        _log("Stage 1: Planner generating DAG...")
        _emit({"type": "stage", "stage": 1, "label": "DAG 任务规划中..."})
        plan, p_tok, c_tok = await self.planner.plan(question)
        total_p += p_tok
        total_c += c_tok
        traces.append(
            TraceEvent(
                step="plan",
                agent="PlannerAgent",
                detail=f"Planned {len(plan.tasks)} DAG tasks.",
                metadata={"task_ids": [t.task_id for t in plan.tasks]},
            )
        )
        _emit({
            "type": "plan_ready",
            "stage": 1,
            "research_goal": plan.research_goal,
            "tasks": [t.model_dump() for t in plan.tasks],
        })

        # 2. DAG Topological Parallel Research
        _log(f"Stage 2: Executing {len(plan.tasks)} DAG tasks...")
        _emit({"type": "stage", "stage": 2, "label": f"并发执行 {len(plan.tasks)} 个 DAG 检索子任务..."})
        try:
            tasks, dag_traces, p_tok, c_tok, degraded = await asyncio.wait_for(
                self.orchestrator.execute(plan, on_task_event=_emit),
                timeout=self.config.orchestrator.global_timeout_seconds,
            )
            traces.extend(dag_traces)
            total_p += p_tok
            total_c += c_tok
        except asyncio.TimeoutError:
            tasks = plan.tasks
            degraded = True
            traces.append(
                TraceEvent(step="global_timeout", agent="DAGOrchestrator", detail="Global timeout triggered synthesis.")
            )

        # 3. Initial Synthesis
        evidences = self.memory.list_all()
        _log(f"Stage 3: Writer synthesizing from {len(evidences)} evidences...")
        _emit({
            "type": "stage",
            "stage": 3,
            "label": f"共享记忆已入库 {len(evidences)} 条去重证据，正在压缩并撰写初稿...",
            "evidence_count": len(evidences),
        })
        md_report, claims, p_tok, c_tok = await self.writer.write(question, tasks, evidences)
        total_p += p_tok
        total_c += c_tok

        # 4. Verifier (Structural + Semantic NLI) + Rework Loop
        _log(f"Stage 4: Verifying {len(claims)} claims (structural + semantic NLI)...")
        _emit({"type": "stage", "stage": 4, "label": f"正在核验 {len(claims)} 条 Claim（结构 + 语义 NLI 门禁）..."})
        verification, vp, vc = await self._verify_claims(claims)
        total_p += vp
        total_c += vc
        replan_round = 0
        while not verification.passed and replan_round < self.config.orchestrator.max_replan_rounds:
            replan_round += 1
            _emit({
                "type": "rework",
                "stage": 4,
                "label": f"引用支持率 {verification.citation_support_rate:.0%} 未达标，触发第 {replan_round} 轮定向 Re-search...",
            })
            rework_tasks = [
                SubTask(task_id=f"RW{replan_round}_{i}", title="Re-search", query=q)
                for i, q in enumerate(verification.rework_queries[:2], start=1)
            ]
            if not rework_tasks:
                break
            for rt in rework_tasks:
                _, summary, _, p_tok, c_tok = await self.researcher.run_task(rt, {})
                total_p += p_tok
                total_c += c_tok
                rt.summary = summary
                rt.status = rt.status.COMPLETED
                tasks.append(rt)
                _emit({"type": "task_update", "task": rt.model_dump()})
            evidences = self.memory.list_all()
            md_report, claims, p_tok, c_tok = await self.writer.write(question, tasks, evidences)
            total_p += p_tok
            total_c += c_tok
            verification, vp, vc = await self._verify_claims(claims)
            total_p += vp
            total_c += vc
            traces.append(
                TraceEvent(
                    step="rework",
                    agent="VerifierAgent",
                    detail=f"Rework round {replan_round}: support_rate={verification.citation_support_rate:.2f}",
                )
            )

        # Snapshot before Red-Blue review for diff inspection
        report_before_review = md_report

        # 5. Red-Blue Adversarial Review Loop with Post-Repair Prose Polish
        rb_rounds = 0
        findings_before = 0
        findings_after = 0
        red_model_used = ""
        blue_model_used = ""
        all_findings: list[RedTeamFinding] = []
        if enable_red_blue:
            prev_count = None
            for r in range(1, self.config.orchestrator.max_red_blue_rounds + 1):
                _log(f"Stage 5: Red-Blue adversarial review round {r}...")
                _emit({"type": "stage", "stage": 5, "label": f"Red-Blue 异构对抗审查第 {r} 轮..."})
                findings, p_tok, c_tok, r_model = await self.adversarial.red_attack(question, md_report, claims)
                total_p += p_tok
                total_c += c_tok
                if r_model:
                    red_model_used = r_model
                if r == 1:
                    findings_before = len(findings)
                    all_findings = list(findings)
                findings_after = len(findings)
                rb_rounds = r
                if not findings:
                    break
                if prev_count is not None and len(findings) >= prev_count:
                    traces.append(
                        TraceEvent(
                            step="red_blue_oscillation_stop",
                            agent="AdversarialReviewAgent",
                            detail="Stopped Red-Blue loop due to non-decreasing findings.",
                        )
                    )
                    break
                prev_count = len(findings)
                claims, bp, bc, b_model = await self.adversarial.blue_repair(question, claims, findings)
                total_p += bp
                total_c += bc
                if b_model:
                    blue_model_used = b_model
                verification, vp, vc = await self._verify_claims(claims)
                total_p += vp
                total_c += vc
                md_report, pp, pc = await self.writer.polish(question, md_report, claims, evidences)
                total_p += pp
                total_c += pc
                traces.append(
                    TraceEvent(
                        step="red_blue_round",
                        agent="AdversarialReviewAgent",
                        detail=f"Round {r}: Red({red_model_used or 'default'}) found {len(findings)}, Blue({blue_model_used or 'default'}) repaired & polished.",
                        metadata={"red_model": red_model_used, "blue_model": blue_model_used},
                    )
                )
                _emit({
                    "type": "red_blue_done",
                    "round": r,
                    "findings": len(findings),
                    "red_model": red_model_used,
                    "blue_model": blue_model_used,
                })

        verification, vp, vc = await self._verify_claims(claims)
        total_p += vp
        total_c += vc
        if not md_report.strip():
            md_report = self.writer.render_markdown(question, claims, evidences)
        red_blue_diff = compute_markdown_diff(report_before_review, md_report)

        latency = round(time.perf_counter() - t0, 4)
        report = ResearchReport(
            question=question,
            research_goal=plan.research_goal,
            tasks=tasks,
            markdown_report=md_report,
            report_before_review=report_before_review,
            red_blue_diff=red_blue_diff,
            claims=claims,
            evidences=evidences,
            verification=verification,
            red_blue_rounds_executed=rb_rounds,
            red_findings_before=findings_before,
            red_findings_after=findings_after,
            red_model_used=red_model_used,
            blue_model_used=blue_model_used,
            red_findings=all_findings,
            total_prompt_tokens=total_p,
            total_completion_tokens=total_c,
            latency_seconds=latency,
            degraded=degraded,
            traces=traces,
        )
        _emit({"type": "complete", "report": report.model_dump()})
        return report


class SingleAgentReActBaseline:
    """Single-agent sequential ReAct baseline (1 search + 1 writer, no DAG/compression/Red-Blue)."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or AppConfig()
        self.llm = build_llm(self.config)
        self.search_backend = build_search(self.config)
        self.memory = SharedMemoryStore(db_path=":memory:")
        raw_compressor = ContextCompressor(enabled=False, max_context_chars=self.config.compressor.max_context_chars)
        self.writer = WriterAgent(self.llm, raw_compressor)
        self.verifier = VerifierAgent(self.memory, min_support_rate=self.config.orchestrator.min_citation_support_rate)

    async def run(self, question: str) -> ResearchReport:
        t0 = time.perf_counter()
        evs = await self.search_backend.search(question, task_id="REACT", top_k=self.config.search.top_k)
        for ev in evs:
            self.memory.add_evidence(ev)
        evidences = self.memory.list_all()
        task = SubTask(task_id="REACT", title="Single-turn search", query=question, summary="Direct single-step retrieval.")
        md_report, claims, p_tok, c_tok = await self.writer.write(question, [task], evidences)
        verification = self.verifier.verify(claims)
        return ResearchReport(
            question=question,
            markdown_report=md_report,
            report_before_review=md_report,
            claims=claims,
            evidences=evidences,
            verification=verification,
            total_prompt_tokens=p_tok,
            total_completion_tokens=c_tok,
            latency_seconds=round(time.perf_counter() - t0, 4),
            traces=[TraceEvent(step="react_baseline", agent="SingleAgentReAct", detail=f"Retrieved {len(evidences)} evidences.")],
        )
