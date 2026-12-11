"""Heterogeneous Red-Blue Adversarial Review Agents with evidence-constrained LLM Blue repair."""

from __future__ import annotations

from deepresearch.agents import parse_json_payload
from deepresearch.llm import LLMClient
from deepresearch.memory import SharedMemoryStore
from deepresearch.schemas import Claim, RedTeamFinding

_RED_SYSTEM = (
    "You are the Red Agent (adversarial reviewer). Inspect the report claims and evidence IDs "
    "for factual gaps, unsupported claims, logical inconsistencies, or missing citations. "
    "Return strictly valid JSON: {\"findings\": [{\"finding_id\", \"severity\", \"category\", "
    "\"target_claim_id\", \"description\", \"suggested_action\", \"suggested_query\"}]}. "
    "suggested_action MUST be one of ADD, DELETE, MODIFY, VERIFY. "
    "If no issues exist, return {\"findings\": []}."
)

_BLUE_SYSTEM = (
    "You are the Blue Agent (evidence-constrained reviser). Given the Red Agent's findings, "
    "the current claims, and verified Evidence snippets from SharedMemoryStore, execute ADD/DELETE/MODIFY/VERIFY repairs. "
    "Every claim in your output MUST cite at least one real [E*] / [A*] ID from the provided Evidences and stay strictly faithful to its snippet. "
    "Delete claims that cannot be grounded in the provided Evidences. "
    "Return strictly valid JSON: {\"claims\": [{\"claim_id\": str, \"text\": str, \"evidence_ids\": list[str]}]}."
)


class AdversarialReviewAgent:
    def __init__(self, llm: LLMClient, memory: SharedMemoryStore) -> None:
        self.llm = llm
        self.memory = memory

    async def red_attack(
        self, question: str, markdown_report: str, claims: list[Claim]
    ) -> tuple[list[RedTeamFinding], int, int, str]:
        """Run Red Agent critique using `red` tier; deterministically catch ungrounded claims."""
        ungrounded = [c for c in claims if not c.grounded]
        claim_lines = [
            f"- [{c.claim_id}] (grounded={c.grounded}, cites={c.evidence_ids}): {c.text}"
            for c in claims
        ]
        flag_hint = "UNGROUNDED_FLAG" if ungrounded else "ALL_GROUNDED"
        user_prompt = (
            f"Question: {question}\nStatus: {flag_hint}\n\n"
            f"Claims:\n" + "\n".join(claim_lines) + f"\n\nReport:\n{markdown_report[:10000]}"
        )
        findings: list[RedTeamFinding] = []
        p_tok, c_tok, model_used = 0, 0, ""
        try:
            resp = await self.llm.generate(_RED_SYSTEM, user_prompt, tier="red")
            p_tok, c_tok, model_used = resp.prompt_tokens, resp.completion_tokens, resp.model
            data = parse_json_payload(resp.content)
            for item in data.get("findings", []):
                findings.append(RedTeamFinding.model_validate(item))
        except Exception:
            pass

        flagged_targets = {f.target_claim_id for f in findings if f.target_claim_id}
        for c in ungrounded:
            if c.claim_id not in flagged_targets:
                findings.append(
                    RedTeamFinding(
                        finding_id=f"AUTO-{c.claim_id}",
                        severity="high",
                        category="citation",
                        target_claim_id=c.claim_id,
                        description=f"Claim {c.claim_id} has no verified evidence in SharedMemoryStore.",
                        suggested_action="DELETE",
                    )
                )
        return findings, p_tok, c_tok, model_used

    def _deterministic_repair(self, claims: list[Claim], findings: list[RedTeamFinding]) -> list[Claim]:
        """Fallback deterministic repair strictly anchored in SharedMemoryStore."""
        by_id = {c.claim_id: c for c in claims}
        for f in findings:
            cid = f.target_claim_id
            if not cid or cid not in by_id:
                continue
            claim = by_id[cid]
            if f.suggested_action == "DELETE" and not claim.grounded:
                del by_id[cid]
            elif f.suggested_action in ("VERIFY", "MODIFY") and not claim.grounded:
                matches = self.memory.query_similar(claim.text, top_k=1)
                if matches:
                    claim.evidence_ids = [matches[0].evidence_id]
                    claim.grounded = True
                    claim.verification_note = f"Repaired by Blue Agent with {matches[0].evidence_id}"
                else:
                    del by_id[cid]
        return list(by_id.values())

    async def blue_repair(
        self,
        question: str,
        claims: list[Claim],
        findings: list[RedTeamFinding],
    ) -> tuple[list[Claim], int, int, str]:
        """Run Blue Agent using `blue` tier with strict SharedMemoryStore grounding enforcement."""
        if not findings:
            return claims, 0, 0, ""

        evidences = self.memory.list_all()
        ev_block = "\n".join(
            f"[{ev.evidence_id}] {ev.title}: {ev.snippet[:350]}"
            for ev in evidences[:12]
        )
        claim_lines = "\n".join(
            f"- [{c.claim_id}] (grounded={c.grounded}, cites={c.evidence_ids}): {c.text}"
            for c in claims
        )
        finding_lines = "\n".join(
            f"- [{f.finding_id}] ({f.suggested_action} on {f.target_claim_id}): {f.description}"
            for f in findings
        )
        user_prompt = (
            f"Question: {question}\n\n"
            f"Current Claims:\n{claim_lines}\n\n"
            f"Red Agent Findings:\n{finding_lines}\n\n"
            f"Verified Evidences:\n{ev_block or 'None'}"
        )

        try:
            resp = await self.llm.generate(_BLUE_SYSTEM, user_prompt, tier="blue")
            data = parse_json_payload(resp.content)
            raw_claims = [Claim.model_validate(c) for c in data.get("claims", [])]
            # Strict grounding guard: filter out any evidence_id not in SharedMemoryStore
            valid_claims: list[Claim] = []
            for c in raw_claims:
                valid_eids = [eid for eid in c.evidence_ids if self.memory.get_by_id(eid) is not None]
                if valid_eids:
                    c.evidence_ids = valid_eids
                    c.grounded = True
                    c.verification_note = f"Blue Agent verified with {', '.join(valid_eids)}"
                    valid_claims.append(c)
            if valid_claims or not any(c.grounded for c in claims):
                return valid_claims, resp.prompt_tokens, resp.completion_tokens, resp.model
        except Exception:
            pass

        return self._deterministic_repair(claims, findings), 0, 0, "deterministic-fallback"
