"""Parallel Researcher Agent."""

from __future__ import annotations

from deepresearch.compressor import ContextCompressor
from deepresearch.llm import LLMClient
from deepresearch.memory import SharedMemoryStore
from deepresearch.search import SearchBackend
from deepresearch.schemas import Evidence, SubTask

_RESEARCHER_SYSTEM = (
    "You are a Researcher Agent. Summarize the retrieved evidence for the sub-task concisely "
    "while preserving exact factual details and evidence IDs."
)


class ResearcherAgent:
    def __init__(
        self,
        llm: LLMClient,
        search_backend: SearchBackend,
        memory: SharedMemoryStore,
        compressor: ContextCompressor,
        top_k: int = 4,
    ) -> None:
        self.llm = llm
        self.search_backend = search_backend
        self.memory = memory
        self.compressor = compressor
        self.top_k = top_k

    async def run_task(
        self,
        task: SubTask,
        dependency_summaries: dict[str, str],
    ) -> tuple[list[Evidence], str, list[str], int, int]:
        """Execute search, store deduplicated evidences, compress context, and summarize."""
        raw_evidences = await self.search_backend.search(task.query, task_id=task.task_id, top_k=self.top_k)
        kept: list[Evidence] = []
        conflicts: list[str] = []

        for ev in raw_evidences:
            inserted, conflict = self.memory.add_evidence(ev)
            if conflict:
                conflicts.append(conflict)
            if inserted:
                kept.append(ev)

        # Fallback: also query shared memory if search yielded duplicates only
        context_evs = kept or self.memory.query_similar(task.query, top_k=self.top_k)
        compressed_ctx = self.compressor.compress(task.query, context_evs)
        dep_text = "\n".join(f"- {tid}: {s}" for tid, s in dependency_summaries.items() if s)

        user_prompt = (
            f"SubTask: {task.title}\nQuery: {task.query}\n"
            f"Dependency Findings:\n{dep_text or 'None'}\n\n"
            f"Compressed Evidence:\n{compressed_ctx or 'No evidence found.'}"
        )
        resp = await self.llm.generate(_RESEARCHER_SYSTEM, user_prompt, tier="fast")
        return kept, resp.content, conflicts, resp.prompt_tokens, resp.completion_tokens
