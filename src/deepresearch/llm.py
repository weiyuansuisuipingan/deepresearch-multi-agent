"""Async LLM client with strong/fast/red/blue model routing, token accounting, and offline Mock mode."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Literal, Protocol
import httpx

from deepresearch.config import LLMConfig

ModelTier = Literal["strong", "fast", "red", "blue"]


@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


class LLMClient(Protocol):
    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        tier: ModelTier = "fast",
    ) -> LLMResponse:
        ...


class OpenAICompatibleClient:
    """Async client supporting OpenAI, DeepSeek, Qwen/DashScope, vLLM, and Ollama endpoints."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def _resolve_tier(self, tier: ModelTier) -> tuple[str, str, str]:
        if tier == "strong":
            model = self.config.strong_model
            base_url = self.config.strong_base_url or self.config.base_url
            key_env = self.config.strong_api_key_env or self.config.api_key_env
        elif tier == "red":
            model = self.config.red_model or self.config.strong_model
            base_url = self.config.red_base_url or self.config.strong_base_url or self.config.base_url
            key_env = self.config.red_api_key_env or self.config.strong_api_key_env or self.config.api_key_env
        elif tier == "blue":
            model = self.config.blue_model or self.config.fast_model
            base_url = self.config.blue_base_url or self.config.fast_base_url or self.config.base_url
            key_env = self.config.blue_api_key_env or self.config.fast_api_key_env or self.config.api_key_env
        else:
            model = self.config.fast_model
            base_url = self.config.fast_base_url or self.config.base_url
            key_env = self.config.fast_api_key_env or self.config.api_key_env
        api_key = os.getenv(key_env, "")
        if not api_key:
            raise RuntimeError(f"Missing API key in env var: {key_env}")
        return model, base_url, api_key

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        tier: ModelTier = "fast",
    ) -> LLMResponse:
        model, base_url, api_key = self._resolve_tier(tier)
        url = f"{base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": model,
            "temperature": self.config.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.is_error:
                raise RuntimeError(
                    f"LLM API error {resp.status_code} ({model} @ {url}): {resp.text[:300]}"
                )
            data = resp.json()

        choice = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        return LLMResponse(
            content=choice,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            model=model,
        )


class MockLLMClient:
    """Deterministic offline LLM client for reproducible testing and CI."""

    async def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        tier: ModelTier = "fast",
    ) -> LLMResponse:
        sys_low = system_prompt.lower()
        p_toks = max(10, len(user_prompt) // 4)

        if "dag planner" in sys_low or "supervisor" in sys_low:
            q_match = re.search(r"Question:\s*(.+)", user_prompt)
            question = q_match.group(1).strip() if q_match else "research topic"
            payload = {
                "research_goal": f"Investigate and verify key facts about: {question}",
                "draft_outline": ["Background & Architecture", "Core Mechanisms & Trade-offs", "Empirical Findings"],
                "tasks": [
                    {"task_id": "T1", "title": "Core Architecture", "query": f"{question} architecture", "depends_on": []},
                    {"task_id": "T2", "title": "Key Mechanisms", "query": f"{question} mechanisms", "depends_on": []},
                    {"task_id": "T3", "title": "Synthesis & Comparison", "query": f"{question} evaluation comparison", "depends_on": ["T1", "T2"]},
                ],
            }
            content = json.dumps(payload, ensure_ascii=False)
        elif "you are the blue agent" in sys_low:
            # Grounded mock repair: keep claims marked grounded=True or matching available [E*]
            ev_ids = list(dict.fromkeys(re.findall(r"\[(E\d+|A\d+)\]", user_prompt)))
            repaired = []
            for m in re.finditer(r"-\s*\[(C\d+)\]\s*\(grounded=(True|False)[^)]*\):\s*(.+)", user_prompt):
                cid, is_grounded, txt = m.group(1), m.group(2) == "True", m.group(3).strip()
                if is_grounded and ev_ids:
                    repaired.append({"claim_id": cid, "text": txt, "evidence_ids": [ev_ids[0]]})
            content = json.dumps({"claims": repaired}, ensure_ascii=False)
        elif "you are the red agent" in sys_low:
            if "UNGROUNDED_FLAG" in user_prompt:
                findings = [
                    {
                        "finding_id": "RF1",
                        "severity": "high",
                        "category": "citation",
                        "target_claim_id": "C1",
                        "description": "Claim lacks direct supporting evidence.",
                        "suggested_action": "VERIFY",
                        "suggested_query": "verify missing evidence",
                    }
                ]
            else:
                findings = []
            content = json.dumps({"findings": findings}, ensure_ascii=False)
        elif "semantic verifier" in sys_low or "entailment" in sys_low:
            ids = re.findall(r"\[(C\d+)\]", user_prompt)
            verdicts = []
            for cid in dict.fromkeys(ids):
                line_match = re.search(rf"\[{cid}\][^\n]*", user_prompt)
                line_txt = line_match.group(0) if line_match else ""
                entailed = "UNSUPPORTED_SEMANTIC" not in line_txt
                verdicts.append({"claim_id": cid, "entailed": entailed, "reason": "Mock NLI check"})
            content = json.dumps({"verdicts": verdicts}, ensure_ascii=False)
        elif "editor" in sys_low and "verified claims" in sys_low:
            lines = ["# DeepResearch Report (Polished)\n", "## Verified Findings\n"]
            for m in re.finditer(r"-\s*\[C\d+\]\s*(.+)", user_prompt):
                lines.append(f"- {m.group(1).strip()}")
            content = json.dumps({"markdown_report": "\n".join(lines)}, ensure_ascii=False)
        elif "writer" in sys_low:
            ev_ids = re.findall(r"\[(E\d+)\]", user_prompt)
            ev_ids = list(dict.fromkeys(ev_ids))
            claims = []
            if ev_ids:
                for idx, eid in enumerate(ev_ids[:3], start=1):
                    claims.append(
                        {
                            "claim_id": f"C{idx}",
                            "text": f"Verified finding {idx} supported by retrieved source [{eid}].",
                            "evidence_ids": [eid],
                        }
                    )
            else:
                claims.append(
                    {
                        "claim_id": "C1",
                        "text": "Insufficient retrieved evidence to assert verified facts.",
                        "evidence_ids": [],
                    }
                )
            lines = ["# DeepResearch Report\n"]
            for c in claims:
                cites = " ".join(f"[{e}]" for e in c["evidence_ids"])
                lines.append(f"- {c['text']} {cites}".strip())
            payload = {"markdown_report": "\n".join(lines), "claims": claims}
            content = json.dumps(payload, ensure_ascii=False)
        else:
            content = json.dumps({"summary": "Synthesized task findings from retrieved evidence."}, ensure_ascii=False)

        c_toks = max(10, len(content) // 4)
        return LLMResponse(content=content, prompt_tokens=p_toks, completion_tokens=c_toks, model=f"mock-{tier}")
