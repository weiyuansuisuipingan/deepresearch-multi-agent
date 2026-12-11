"""Supervisor / DAG Planner Agent."""

from __future__ import annotations

from deepresearch.agents import parse_json_payload
from deepresearch.llm import LLMClient
from deepresearch.schemas import DAGPlan, SubTask

_PLANNER_SYSTEM = (
    "You are a Supervisor & DAG Planner for a DeepResearch system. "
    "Decompose the user's research question into a Directed Acyclic Graph (DAG) of 3 to 5 focused, complementary sub-tasks "
    "(e.g., core concepts/mechanisms, mathematical formulation/algorithms, empirical benchmarks/applications, and limitations). "
    "Independent tasks must have depends_on=[] so they execute concurrently; synthesis tasks should depend on prior task_ids. "
    "IMPORTANT: Write 'research_goal' and 'title' in the same language as the user's question, "
    "but ALWAYS write 'query' as concise ENGLISH search keywords (3 to 7 words, no punctuation or full sentences, "
    "e.g. 'reinforcement learning Markov decision process', 'PPO actor critic algorithm') so Wikipedia and arXiv return relevant hits. "
    "Return strictly valid JSON with keys: research_goal (str), draft_outline (list[str]), "
    "tasks (list of {\"task_id\": \"T1\", \"title\": str, \"query\": str, \"depends_on\": list[str]})."
)


class PlannerAgent:
    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    async def plan(self, question: str) -> tuple[DAGPlan, int, int]:
        user_prompt = f"Question: {question}"
        resp = await self.llm.generate(_PLANNER_SYSTEM, user_prompt, tier="strong")
        try:
            data = parse_json_payload(resp.content)
            tasks = [SubTask.model_validate(t) for t in data.get("tasks", [])]
            if not tasks:
                raise ValueError("Empty tasks in DAGPlan")
            plan = DAGPlan(
                research_goal=data.get("research_goal", question),
                draft_outline=data.get("draft_outline", []),
                tasks=tasks,
            )
        except Exception:
            plan = DAGPlan(
                research_goal=question,
                draft_outline=["Overview", "Key Evidence"],
                tasks=[SubTask(task_id="T1", title="Primary Research", query=question, depends_on=[])],
            )
        return plan, resp.prompt_tokens, resp.completion_tokens
