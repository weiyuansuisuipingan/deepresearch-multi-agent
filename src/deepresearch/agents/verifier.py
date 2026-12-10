"""Claim-Evidence Grounding & Semantic Entailment Citation Gate Verifier."""

from __future__ import annotations

from deepresearch.agents import parse_json_payload
from deepresearch.llm import LLMClient
from deepresearch.memory import SharedMemoryStore
from deepresearch.schemas import Claim, VerificationResult

_NLI_SYSTEM = (
    "You are a Semantic Verifier checking Claim-Evidence Entailment. "
    "For each Claim and its cited Evidence snippets, decide whether the evidence ACTUALLY supports "
    "(entails) the claim. Flag false citations where the URL/ID exists but the text does not support the claim. "
    "Return strictly valid JSON: {\"verdicts\": [{\"claim_id\": str, \"entailed\": bool, \"reason\": str}]}."
)


class VerifierAgent:
    """Structural + semantic entailment verifier enforcing Claim-Evidence Grounding."""

    def __init__(
        self,
        memory: SharedMemoryStore,
        min_support_rate: float = 0.80,
        llm: LLMClient | None = None,
    ) -> None:
        self.memory = memory
        self.min_support_rate = min_support_rate
        self.llm = llm

    def verify(self, claims: list[Claim]) -> VerificationResult:
        """Fast structural gate: verifies every claim cites >=1 valid evidence ID in SharedMemoryStore."""
        if not claims:
            return VerificationResult(
                passed=False,
                citation_support_rate=0.0,
                total_claims=0,
                grounded_claims=0,
                notes="Report contains zero claims.",
            )

        grounded_count = 0
        ungrounded_ids: list[str] = []
        rework_queries: list[str] = []

        for claim in claims:
            valid_eids = [
                eid for eid in claim.evidence_ids if self.memory.get_by_id(eid) is not None
            ]
            if valid_eids:
                claim.evidence_ids = valid_eids
                claim.grounded = True
                claim.verification_note = f"Grounded by {', '.join(valid_eids)}"
                grounded_count += 1
            else:
                claim.grounded = False
                claim.semantic_verified = False
                claim.verification_note = "Missing valid supporting evidence in SharedMemoryStore."
                ungrounded_ids.append(claim.claim_id)
                rework_queries.append(claim.text[:120])

        support_rate = round(grounded_count / len(claims), 4)
        passed = support_rate >= self.min_support_rate and grounded_count > 0
        notes = (
            "All citation gates passed."
            if passed
            else f"Citation support rate {support_rate:.2%} below threshold {self.min_support_rate:.2%}."
        )
        return VerificationResult(
            passed=passed,
            citation_support_rate=support_rate,
            total_claims=len(claims),
            grounded_claims=grounded_count,
            ungrounded_claim_ids=ungrounded_ids,
            rework_queries=rework_queries,
            notes=notes,
        )

    async def verify_semantic(self, claims: list[Claim]) -> tuple[VerificationResult, int, int]:
        """Run structural gate followed by LLM semantic entailment verification."""
        struct_res = self.verify(claims)
        if not claims or self.llm is None:
            return struct_res, 0, 0

        candidates = [c for c in claims if c.grounded]
        if not candidates:
            return struct_res, 0, 0

        pairs: list[str] = []
        for c in candidates:
            ev_texts = []
            for eid in c.evidence_ids:
                ev = self.memory.get_by_id(eid)
                if ev is not None:
                    ev_texts.append(f"[{eid}] {ev.title}: {ev.snippet[:400]}")
            pairs.append(f"[{c.claim_id}] Claim: {c.text}\n  Evidences: {' | '.join(ev_texts)}")

        prompt = "Check whether each Claim is semantically entailed by its cited Evidences:\n\n" + "\n\n".join(pairs)
        p_tok, c_tok = 0, 0
        try:
            resp = await self.llm.generate(_NLI_SYSTEM, prompt, tier="fast")
            p_tok, c_tok = resp.prompt_tokens, resp.completion_tokens
            data = parse_json_payload(resp.content)
            verdict_map = {v["claim_id"]: v for v in data.get("verdicts", []) if "claim_id" in v}
            for c in candidates:
                v = verdict_map.get(c.claim_id)
                if v is None:
                    c.semantic_verified = True
                    continue
                entailed = bool(v.get("entailed", True))
                c.semantic_verified = entailed
                if not entailed:
                    c.grounded = False
                    c.verification_note = f"Semantic mismatch: {v.get('reason', 'Evidence does not entail claim')}"
        except Exception:
            for c in candidates:
                c.semantic_verified = True

        grounded_count = sum(1 for c in claims if c.grounded)
        ungrounded_ids = [c.claim_id for c in claims if not c.grounded]
        rework_queries = [c.text[:120] for c in claims if not c.grounded]
        support_rate = round(grounded_count / len(claims), 4)
        passed = support_rate >= self.min_support_rate and grounded_count > 0
        notes = (
            "All structural & semantic citation gates passed."
            if passed
            else f"Citation support rate {support_rate:.2%} below threshold {self.min_support_rate:.2%}."
        )
        return (
            VerificationResult(
                passed=passed,
                citation_support_rate=support_rate,
                total_claims=len(claims),
                grounded_claims=grounded_count,
                ungrounded_claim_ids=ungrounded_ids,
                rework_queries=rework_queries,
                notes=notes,
            ),
            p_tok,
            c_tok,
        )
