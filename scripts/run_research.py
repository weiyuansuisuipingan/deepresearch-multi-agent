"""CLI entry point for running a single DeepResearch query."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from deepresearch.config import load_config
from deepresearch.pipeline import DeepResearchPipeline


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Run DeepResearch Multi-Agent on a query.")
    parser.add_argument("--question", required=True, help="Research question to investigate.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--no-red-blue", action="store_true", help="Disable Red-Blue adversarial review.")
    parser.add_argument("--persist-memory", action="store_true", help="Keep prior evidences in SQLite memory across runs.")
    parser.add_argument("--show-diff", action="store_true", help="Print Red-Blue before/after diff.")
    parser.add_argument("--out", default="outputs/latest_report.md", help="Output markdown path.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pipeline = DeepResearchPipeline(config=cfg)
    if not args.persist_memory:
        pipeline.memory.clear()
    try:
        report = await pipeline.run(args.question, enable_red_blue=not args.no_red_blue, verbose=True)
    finally:
        pipeline.memory.close()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report.markdown_report, encoding="utf-8")

    trace_path = out_path.with_suffix(".json")
    trace_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")

    print(f"Report written to: {out_path}")
    print(f"Full JSON trace written to: {trace_path}")
    print(
        json.dumps(
            {
                "passed": report.verification.passed,
                "citation_support_rate": report.verification.citation_support_rate,
                "claims": len(report.claims),
                "evidences": len(report.evidences),
                "red_blue_rounds": report.red_blue_rounds_executed,
                "red_findings_before": report.red_findings_before,
                "red_findings_after": report.red_findings_after,
                "latency_seconds": report.latency_seconds,
            },
            ensure_ascii=False,
        )
    )
    if args.show_diff:
        print("\n=== RED-BLUE BEFORE/AFTER DIFF ===")
        print(report.red_blue_diff or "(No changes between before and after Red-Blue review)")


if __name__ == "__main__":
    asyncio.run(_main())
