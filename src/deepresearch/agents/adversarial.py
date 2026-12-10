"""Red-Blue Adversarial Review Agents with oscillation and convergence detection."""

from __future__ import annotations

from deepresearch.agents import parse_json_payload
from deepresearch.llm import LLMClient
from deepresearch.memory import SharedMemoryStore
from deepresearch.schemas import Claim, RedTeamFinding

_RED_SYSTEM = (
    "You are the Red Agent (adversarial reviewer). Inspect the report claims and evidence IDs "
    "for factual gaps, unsupported claims, logical inconsistencies, or missing citations. "
    "Return strictly JSON: {\"findings\": [{\"finding_id\", \"severity\", \"category\", "
    "\"target_claim_id\", \"description\", \"suggested_action\", \"suggested_query\"}]}. "
    "If no issues exist, return {\"findings\": []}."
)


class AdversarialReviewAgent:
    def __init__(self, llm: LLMClient, memory: SharedMemoryStore) -> None:
        self.llm = llm
        self.memory = memory

    async def red_attack(
        self, question: str, markdown_report: str, claims: list[Claim]
    ) -> tuple[list[RedTeamFinding], int, int]:
        """Run Red Agent critique; also deterministically flag ungrounded claims."""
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
        try:
            resp = await self.llm.generate(_RED_SYSTEM, user_prompt, tier="strong")
            p_tok, c_tok = resp.prompt_tokens, resp.completion_tokens
            data = parse_json_payload(resp.content)
            for item in data.get("findings", []):
                findings.append(RedTeamFinding.model_validate(item))
        except Exception:
            p_tok, c_tok = 0, 0

        # Ensure deterministic catch of any ungrounded claim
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
        return findings, p_tok, c_tok

    def blue_repair(self, claims: list[Claim], findings: list[RedTeamFinding]) -> list[Claim]:
        """Blue Agent executes ADD/DELETE/MODIFY/VERIFY repairs deterministically."""
        by_id = {c.claim_id: c for c in claims}
        for f in findings:
            cid = f.target_claim_id
            if not cid or cid not in by_id:
                continue
            claim = by_id[cid]
            if f.suggested_action == "DELETE" and not claim.grounded:
                del by_id[cid]
            elif f.suggested_action in ("VERIFY", "MODIFY") and not claim.grounded:
                # Attempt to match from shared memory before deleting
                matches = self.memory.query_similar(claim.text, top_k=1)
                if matches:
                    claim.evidence_ids = [matches[0].evidence_id]
                    claim.grounded = True
                    claim.verification_note = f"Repaired by Blue Agent with {matches[0].evidence_id}"
                else:
                    del by_id[cid]
        return list(by_id.values())
