"""4-Way Ablation Evaluation Harness with Objective Concept Recall, Bootstrap 95% CI, Cohen's d, and LLM-as-Judge."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
import numpy as np

from deepresearch.agents import parse_json_payload
from deepresearch.config import AppConfig, load_config
from deepresearch.memory import SharedMemoryStore
from deepresearch.pipeline import DeepResearchPipeline, SingleAgentReActBaseline, build_llm

_JUDGE_SYSTEM = (
    "You are an impartial evaluator (LLM-as-Judge) scoring a DeepResearch report on 5 dimensions "
    "from 1 to 5 (integer or float): factuality, completeness, coherence, citation_accuracy, depth. "
    "Return strictly JSON: {\"factuality\": float, \"completeness\": float, \"coherence\": float, "
    "\"citation_accuracy\": float, \"depth\": float, \"overall\": float}."
)


def bootstrap_ci(values: list[float], n_boot: int = 1000, seed: int = 42) -> tuple[float, float]:
    """Compute 95% bootstrap confidence interval for the mean."""
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = [float(rng.choice(arr, size=len(arr), replace=True).mean()) for _ in range(n_boot)]
    return round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)


def cohens_d(group_a: list[float], group_b: list[float]) -> float:
    """Compute standardized effect size Cohen's d (group_b - group_a)."""
    if len(group_a) < 2 or len(group_b) < 2:
        return 0.0
    a = np.asarray(group_a, dtype=np.float64)
    b = np.asarray(group_b, dtype=np.float64)
    var_a = float(a.var(ddof=1))
    var_b = float(b.var(ddof=1))
    pooled = math.sqrt(((len(a) - 1) * var_a + (len(b) - 1) * var_b) / (len(a) + len(b) - 2))
    if pooled == 0:
        return 0.0
    return round(float((b.mean() - a.mean()) / pooled), 4)


def compute_concept_recall(markdown_report: str, reference_keywords: list[str]) -> float:
    """Objective concept coverage recall against reference domain keywords."""
    if not reference_keywords:
        return 1.0
    low = markdown_report.lower()
    hits = sum(1 for kw in reference_keywords if kw.lower() in low)
    return round(hits / len(reference_keywords), 4)


async def judge_report(cfg: AppConfig, question: str, markdown_report: str, num_evidences: int) -> float:
    """Score a generated report using LLM-as-Judge (1-5 overall)."""
    llm = build_llm(cfg)
    prompt = (
        f"Question: {question}\nRetrieved Evidence Count: {num_evidences}\n\n"
        f"Report:\n{markdown_report[:4000]}"
    )
    resp = await llm.generate(_JUDGE_SYSTEM, prompt, tier="strong")
    try:
        data = parse_json_payload(resp.content)
        if "overall" in data:
            return round(float(data["overall"]), 4)
        vals = [float(data[k]) for k in ("factuality", "completeness", "coherence", "citation_accuracy", "depth") if k in data]
        return round(sum(vals) / len(vals), 4) if vals else 0.0
    except Exception:
        return 0.0


async def run_ablation_arm(
    questions: list[dict],
    base_cfg: AppConfig,
    arm: str,
    use_judge: bool = False,
) -> list[dict]:
    """Run one experimental arm across all questions."""
    rows: list[dict] = []
    for idx, item in enumerate(questions, start=1):
        print(f"[{arm}] ({idx}/{len(questions)}) Running {item['id']}...", flush=True)
        cfg = base_cfg.model_copy(deep=True)
        if arm == "react_baseline":
            runner = SingleAgentReActBaseline(config=cfg)
            try:
                report = await runner.run(item["question"])
            finally:
                runner.memory.close()
        else:
            if arm == "dag_no_compress":
                cfg.compressor.enabled = False
                enable_rb = False
            elif arm == "dag_no_red_blue":
                cfg.compressor.enabled = True
                enable_rb = False
            else:  # "full"
                cfg.compressor.enabled = True
                enable_rb = True
            mem = SharedMemoryStore(db_path=":memory:", dedup_threshold=cfg.memory.dedup_similarity_threshold)
            pipeline = DeepResearchPipeline(config=cfg, memory=mem)
            try:
                report = await pipeline.run(item["question"], enable_red_blue=enable_rb)
            finally:
                mem.close()

        judge_score = None
        if use_judge:
            judge_score = await judge_report(cfg, item["question"], report.markdown_report, len(report.evidences))

        rows.append(
            {
                "id": item["id"],
                "passed": report.verification.passed,
                "citation_support_rate": report.verification.citation_support_rate,
                "concept_recall": compute_concept_recall(
                    report.markdown_report, item.get("reference_keywords", [])
                ),
                "claims": len(report.claims),
                "grounded_claims": report.verification.grounded_claims,
                "evidences": len(report.evidences),
                "red_findings_before": report.red_findings_before,
                "red_findings_after": report.red_findings_after,
                "tokens": report.total_prompt_tokens + report.total_completion_tokens,
                "latency_seconds": report.latency_seconds,
                "judge_overall": judge_score,
            }
        )
    return rows


def summarize_group(rows: list[dict]) -> dict:
    support = [r["citation_support_rate"] for r in rows]
    recall = [r["concept_recall"] for r in rows]
    summary = {
        "n": len(rows),
        "pass_rate": round(sum(1 for r in rows if r["passed"]) / max(1, len(rows)), 4),
        "mean_support_rate": round(float(np.mean(support)), 4),
        "ci_95_support_rate": bootstrap_ci(support),
        "mean_concept_recall": round(float(np.mean(recall)), 4),
        "ci_95_concept_recall": bootstrap_ci(recall),
        "avg_claims": round(float(np.mean([r["claims"] for r in rows])), 2),
        "avg_evidences": round(float(np.mean([r["evidences"] for r in rows])), 2),
        "avg_tokens": round(float(np.mean([r["tokens"] for r in rows])), 1),
        "avg_latency_seconds": round(float(np.mean([r["latency_seconds"] for r in rows])), 2),
    }
    judge_vals = [r["judge_overall"] for r in rows if r["judge_overall"] is not None]
    if judge_vals:
        summary["mean_judge_overall"] = round(float(np.mean(judge_vals)), 4)
        summary["ci_95_judge"] = bootstrap_ci(judge_vals)
    return summary


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DeepResearch Multi-Agent across ablation arms.")
    parser.add_argument("--eval-file", default="data/sample_eval.jsonl")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--ablations",
        default="dag_no_red_blue,full",
        help="Comma-separated arms: react_baseline,dag_no_compress,dag_no_red_blue,full",
    )
    parser.add_argument("--limit", type=int, default=0, help="Limit number of questions (0 = all).")
    parser.add_argument("--judge", action="store_true", help="Enable LLM-as-Judge 5-dim scoring.")
    parser.add_argument("--out", default="outputs/eval_summary.json", help="Save JSON evaluation report.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    questions = [
        json.loads(line)
        for line in Path(args.eval_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit > 0:
        questions = questions[: args.limit]

    arms = [a.strip() for a in args.ablations.split(",") if a.strip()]
    arm_rows: dict[str, list[dict]] = {}
    summary_out: dict[str, object] = {
        "config": args.config,
        "llm_strong": cfg.llm.strong_model,
        "llm_fast": cfg.llm.fast_model,
        "search_backend": cfg.search.backend,
        "embedding_provider": cfg.retrieval.embedding_provider,
        "rerank_provider": cfg.retrieval.rerank_provider,
        "semantic_verify": cfg.orchestrator.enable_semantic_verify,
    }

    for arm in arms:
        rows = await run_ablation_arm(questions, cfg, arm=arm, use_judge=args.judge)
        arm_rows[arm] = rows
        summary_out[arm] = summarize_group(rows)

    if "dag_no_red_blue" in arm_rows and "full" in arm_rows:
        s_a = [r["citation_support_rate"] for r in arm_rows["dag_no_red_blue"]]
        s_b = [r["citation_support_rate"] for r in arm_rows["full"]]
        summary_out["cohens_d_support_rate_full_vs_no_rb"] = cohens_d(s_a, s_b)
    if "react_baseline" in arm_rows and "full" in arm_rows:
        r_a = [r["concept_recall"] for r in arm_rows["react_baseline"]]
        r_b = [r["concept_recall"] for r in arm_rows["full"]]
        summary_out["cohens_d_concept_recall_full_vs_react"] = cohens_d(r_a, r_b)

    full_payload = dict(summary_out)
    full_payload["per_question"] = arm_rows

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(full_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary_out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(_main())
