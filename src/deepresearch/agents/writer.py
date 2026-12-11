"""Writer Agent: synthesizes structured Markdown report with traceable inline citations and post-repair polishing."""

from __future__ import annotations

import re
from deepresearch.agents import parse_json_payload
from deepresearch.compressor import ContextCompressor
from deepresearch.llm import LLMClient
from deepresearch.schemas import Claim, Evidence, SubTask

_WRITER_SYSTEM = (
    "You are a DeepResearch Writer Agent. Synthesize a clear, well-structured Markdown report "
    "with headings (## Overview, ## Core Mechanisms, ## Empirical Evidence & Limitations, ## References; "
    "write headings and prose in the SAME language as the user's question, e.g. Chinese if the question is Chinese) "
    "from the compressed evidences. Every factual claim MUST cite at least one [E*] ID present in the evidences, "
    "and if retrieved evidence lacks empirical numbers or details, explicitly state that gap instead of inventing facts. "
    "Return strictly valid JSON with keys: markdown_report (str), "
    "claims (list of {\"claim_id\": \"C1\", \"text\": str, \"evidence_ids\": [\"E1\"]})."
)

_POLISH_SYSTEM = (
    "You are a DeepResearch Editor. A Red-Blue adversarial audit updated the list of verified claims. "
    "Revise the existing Markdown report (keeping the same language as the user's question) so it ONLY asserts the verified claims below (with their [E*] citations), "
    "removes any unsupported sentences, and preserves clean section headings and smooth prose. "
    "Return strictly valid JSON: {\"markdown_report\": str}."
)

_CITE_RE = re.compile(r"\[(E\d+|A\d+)\]")
_SENT_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")


class WriterAgent:
    def __init__(self, llm: LLMClient, compressor: ContextCompressor) -> None:
        self.llm = llm
        self.compressor = compressor

    @staticmethod
    def extract_claims_from_markdown(md: str) -> list[Claim]:
        """Fallback claim extractor when LLM omits the structured claims array."""
        claims: list[Claim] = []
        idx = 0
        for raw_line in _SENT_RE.split(md):
            line = raw_line.strip().lstrip("-*# ").strip()
            if len(line) < 15:
                continue
            cites = list(dict.fromkeys(_CITE_RE.findall(line)))
            if cites:
                idx += 1
                claims.append(Claim(claim_id=f"C{idx}", text=line, evidence_ids=cites))
        return claims

    async def write(
        self,
        question: str,
        tasks: list[SubTask],
        evidences: list[Evidence],
    ) -> tuple[str, list[Claim], int, int]:
        compressed = self.compressor.compress(question, evidences)
        task_summaries = "\n".join(
            f"- {t.task_id} ({t.title}): {t.summary}" for t in tasks if t.summary
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Task Summaries:\n{task_summaries or 'None'}\n\n"
            f"Compressed Evidences:\n{compressed or 'None'}"
        )
        resp = await self.llm.generate(_WRITER_SYSTEM, user_prompt, tier="fast")
        try:
            data = parse_json_payload(resp.content)
            md = data.get("markdown_report", "").strip()
            claims = [Claim.model_validate(c) for c in data.get("claims", [])]
            if not md:
                raise ValueError("Empty markdown_report")
            if not claims:
                claims = self.extract_claims_from_markdown(md)
        except Exception:
            claims = [
                Claim(
                    claim_id=f"C{i}",
                    text=f"Evidence-backed finding from {ev.title} [{ev.evidence_id}].",
                    evidence_ids=[ev.evidence_id],
                )
                for i, ev in enumerate(evidences[:3], start=1)
            ]
            md = self.render_markdown(question, claims, evidences)
        return md, claims, resp.prompt_tokens, resp.completion_tokens

    async def polish(
        self,
        question: str,
        markdown_report: str,
        claims: list[Claim],
        evidences: list[Evidence],
    ) -> tuple[str, int, int]:
        """Re-render coherent prose around repaired claims instead of falling back to bullet lists."""
        if not claims:
            return self.render_markdown(question, claims, evidences), 0, 0
        claim_lines = "\n".join(
            f"- [{c.claim_id}] {c.text} ({' '.join(f'[{e}]' for e in c.evidence_ids)})"
            for c in claims
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Verified Claims:\n{claim_lines}\n\n"
            f"Draft Markdown:\n{markdown_report[:12000]}"
        )
        try:
            resp = await self.llm.generate(_POLISH_SYSTEM, user_prompt, tier="fast")
            data = parse_json_payload(resp.content)
            polished = data.get("markdown_report", "").strip()
            if polished:
                if "## References" not in polished and "## 参考文献" not in polished and evidences:
                    used_ids = {eid for c in claims for eid in c.evidence_ids}
                    ref_lines = ["", "## References", ""]
                    for ev in evidences:
                        if not used_ids or ev.evidence_id in used_ids:
                            ref_lines.append(f"- **[{ev.evidence_id}]** [{ev.title}]({ev.normalized_url})")
                    polished = polished + "\n" + "\n".join(ref_lines)
                return polished, resp.prompt_tokens, resp.completion_tokens
        except Exception:
            pass
        return self.render_markdown(question, claims, evidences), 0, 0

    @staticmethod
    def render_markdown(question: str, claims: list[Claim], evidences: list[Evidence]) -> str:
        lines = [f"# DeepResearch Report: {question}", "", "## Key Findings", ""]
        if claims:
            for c in claims:
                cites = " ".join(f"[{eid}]" for eid in c.evidence_ids)
                lines.append(f"- {c.text} {cites}".strip())
        else:
            lines.append("- No verified claims met the citation gate.")
        lines.extend(["", "## References", ""])
        used_ids = {eid for c in claims for eid in c.evidence_ids}
        for ev in evidences:
            if not used_ids or ev.evidence_id in used_ids:
                lines.append(f"- **[{ev.evidence_id}]** [{ev.title}]({ev.normalized_url})")
        return "\n".join(lines)
