"""DAG topological async orchestrator with Semaphore concurrency and timeout degradation."""

from __future__ import annotations

import asyncio
from typing import Any, Callable
from deepresearch.agents.researcher import ResearcherAgent
from deepresearch.schemas import DAGPlan, SubTask, TaskStatus, TraceEvent


class DAGOrchestrator:
    """Executes a DAGPlan in topological waves with bounded concurrency."""

    def __init__(
        self,
        researcher: ResearcherAgent,
        max_concurrency: int = 3,
        task_timeout_seconds: float = 45.0,
    ) -> None:
        self.researcher = researcher
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.task_timeout_seconds = task_timeout_seconds

    @staticmethod
    def validate_dag(tasks: list[SubTask]) -> None:
        """Detect missing dependencies or cycles using Kahn's algorithm."""
        id_set = {t.task_id for t in tasks}
        indegree: dict[str, int] = {t.task_id: 0 for t in tasks}
        adj: dict[str, list[str]] = {t.task_id: [] for t in tasks}

        for t in tasks:
            for dep in t.depends_on:
                if dep not in id_set:
                    raise ValueError(f"Task {t.task_id} depends on unknown task {dep}")
                adj[dep].append(t.task_id)
                indegree[t.task_id] += 1

        queue = [tid for tid, deg in indegree.items() if deg == 0]
        visited = 0
        while queue:
            curr = queue.pop(0)
            visited += 1
            for nxt in adj[curr]:
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)

        if visited != len(tasks):
            raise ValueError("Cycle detected in DAGPlan tasks.")

    async def execute(
        self,
        plan: DAGPlan,
        on_task_event: Callable[[dict[str, Any]], Any] | None = None,
    ) -> tuple[list[SubTask], list[TraceEvent], int, int, bool]:
        """Run all DAG tasks wave by wave. Returns (tasks, traces, prompt_toks, comp_toks, degraded)."""
        self.validate_dag(plan.tasks)
        task_map: dict[str, SubTask] = {t.task_id: t for t in plan.tasks}
        traces: list[TraceEvent] = []
        total_p = 0
        total_c = 0
        degraded = False

        def _emit(payload: dict[str, Any]) -> None:
            if on_task_event is not None:
                try:
                    on_task_event(payload)
                except Exception:
                    pass

        async def _run_single(task: SubTask) -> tuple[int, int]:
            nonlocal degraded
            async with self.semaphore:
                task.status = TaskStatus.RUNNING
                _emit({"type": "task_update", "task": task.model_dump()})
                dep_summaries = {
                    dep: task_map[dep].summary
                    for dep in task.depends_on
                    if task_map[dep].status == TaskStatus.COMPLETED
                }
                try:
                    kept, summary, conflicts, p_tok, c_tok = await asyncio.wait_for(
                        self.researcher.run_task(task, dep_summaries),
                        timeout=self.task_timeout_seconds,
                    )
                    task.evidence_ids = [e.evidence_id for e in kept]
                    task.summary = summary
                    task.status = TaskStatus.COMPLETED
                    traces.append(
                        TraceEvent(
                            step="dag_task_done",
                            agent="ResearcherAgent",
                            detail=f"{task.task_id} completed with {len(kept)} new evidences.",
                            metadata={"conflicts": conflicts, "evidence_ids": task.evidence_ids},
                        )
                    )
                    _emit({"type": "task_update", "task": task.model_dump(), "conflicts": conflicts})
                    return p_tok, c_tok
                except asyncio.TimeoutError:
                    task.status = TaskStatus.FAILED
                    task.error = f"Timed out after {self.task_timeout_seconds}s"
                    degraded = True
                    traces.append(
                        TraceEvent(
                            step="dag_task_timeout",
                            agent="ResearcherAgent",
                            detail=f"{task.task_id} timed out.",
                        )
                    )
                    _emit({"type": "task_update", "task": task.model_dump()})
                    return 0, 0
                except Exception as exc:
                    task.status = TaskStatus.FAILED
                    task.error = str(exc)
                    degraded = True
                    traces.append(
                        TraceEvent(
                            step="dag_task_failed",
                            agent="ResearcherAgent",
                            detail=f"{task.task_id} failed: {exc}",
                        )
                    )
                    _emit({"type": "task_update", "task": task.model_dump()})
                    return 0, 0

        while True:
            ready = [
                t
                for t in plan.tasks
                if t.status == TaskStatus.PENDING
                and all(
                    task_map[d].status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.SKIPPED)
                    for d in t.depends_on
                )
            ]
            if not ready:
                break
            results = await asyncio.gather(*(_run_single(t) for t in ready))
            for p_tok, c_tok in results:
                total_p += p_tok
                total_c += c_tok

        return plan.tasks, traces, total_p, total_c, degraded
