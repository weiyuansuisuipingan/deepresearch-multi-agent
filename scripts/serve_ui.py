"""FastAPI interactive dashboard for DeepResearch Multi-Agent (DAG traces, Red-Blue Diff, Citations)."""

from __future__ import annotations

import argparse
from pathlib import Path
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn

from deepresearch.config import load_config
from deepresearch.pipeline import DeepResearchPipeline

app = FastAPI(title="DeepResearch Multi-Agent UI")

_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>DeepResearch Multi-Agent Workbench</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 24px auto; max-width: 1040px; padding: 0 16px; background: #0f172a; color: #e2e8f0; }
  h1 { color: #38bdf8; margin-bottom: 4px; }
  .card { background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-top: 16px; }
  input, select, button { padding: 10px 12px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #f8fafc; font-size: 14px; }
  button { background: #0284c7; border: none; cursor: pointer; font-weight: 600; }
  button:disabled { opacity: 0.5; cursor: wait; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  .row input[type=text] { flex: 1; min-width: 300px; }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin-top: 12px; }
  .metric { background: #0f172a; padding: 10px; border-radius: 8px; border: 1px solid #334155; }
  .metric b { display: block; font-size: 18px; color: #38bdf8; }
  pre { background: #020617; padding: 12px; border-radius: 8px; overflow-x: auto; white-space: pre-wrap; font-size: 13px; border: 1px solid #334155; }
  .tabs { display: flex; gap: 8px; margin-bottom: 10px; }
  .tab { background: #334155; padding: 6px 12px; border-radius: 6px; cursor: pointer; font-size: 13px; }
  .tab.active { background: #0284c7; }
</style>
</head>
<body>
  <h1>DeepResearch Multi-Agent</h1>
  <p style="color:#94a3b8;margin-top:0">DAG Parallel Execution · 3-Level Compression · Semantic Citation Gate · Red-Blue Review</p>
  <div class="card">
    <div class="row">
      <input id="q" type="text" value="How does GRPO differ from PPO in LLM reasoning?" placeholder="Enter a complex research question..." />
      <select id="cfg">
        <option value="configs/default.yaml">Offline Mock + Local BM25</option>
        <option value="configs/qwen_hybrid.yaml">Qwen 3.7/Plus/Flash + Wiki/arXiv</option>
        <option value="configs/deepseek_multi.yaml">DeepSeek + Wiki/arXiv</option>
      </select>
      <label><input id="rb" type="checkbox" checked /> Red-Blue Review</label>
      <button id="go" onclick="runResearch()">Run Research</button>
    </div>
    <div id="status" style="margin-top:10px;color:#94a3b8;font-size:13px;">Ready.</div>
  </div>
  <div id="out" style="display:none">
    <div class="metrics" id="metrics"></div>
    <div class="card">
      <div class="tabs">
        <div class="tab active" onclick="showTab('report', this)">Final Report</div>
        <div class="tab" onclick="showTab('diff', this)">Before / After Diff</div>
        <div class="tab" onclick="showTab('traces', this)">DAG & Agent Traces</div>
        <div class="tab" onclick="showTab('evidences', this)">Evidences</div>
      </div>
      <pre id="panel"></pre>
    </div>
  </div>
<script>
let lastData = null;
function showTab(name, el) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  el.classList.add('active');
  if (!lastData) return;
  if (name === 'report') document.getElementById('panel').textContent = lastData.markdown_report;
  if (name === 'diff') document.getElementById('panel').textContent = lastData.red_blue_diff || '(No changes between pre-review and post-review reports)';
  if (name === 'traces') document.getElementById('panel').textContent = JSON.stringify(lastData.traces, null, 2);
  if (name === 'evidences') document.getElementById('panel').textContent = JSON.stringify(lastData.evidences, null, 2);
}
async function runResearch() {
  const btn = document.getElementById('go');
  btn.disabled = true;
  document.getElementById('status').textContent = 'Running DAG Planner -> Parallel Researchers -> Verifier -> Red-Blue Review...';
  try {
    const res = await fetch('/api/research', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        question: document.getElementById('q').value,
        config_path: document.getElementById('cfg').value,
        enable_red_blue: document.getElementById('rb').checked
      })
    });
    lastData = await res.json();
    document.getElementById('out').style.display = 'block';
    document.getElementById('metrics').innerHTML = `
      <div class="metric">Citation Gate<b>${lastData.verification.passed ? 'PASS' : 'FAIL'} (${(lastData.verification.citation_support_rate*100).toFixed(0)}%)</b></div>
      <div class="metric">Claims Grounded<b>${lastData.verification.grounded_claims} / ${lastData.verification.total_claims}</b></div>
      <div class="metric">Evidences<b>${lastData.evidences.length}</b></div>
      <div class="metric">Red Findings<b>${lastData.red_findings_before} → ${lastData.red_findings_after}</b></div>
      <div class="metric">Latency<b>${lastData.latency_seconds}s</b></div>
    `;
    showTab('report', document.querySelector('.tab'));
    document.getElementById('status').textContent = 'Completed.';
  } catch (e) {
    document.getElementById('status').textContent = 'Error: ' + e;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>"""


class ResearchRequest(BaseModel):
    question: str
    config_path: str = "configs/default.yaml"
    enable_red_blue: bool = True


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return _HTML


@app.post("/api/research")
async def api_research(req: ResearchRequest):
    cfg = load_config(Path(req.config_path))
    pipeline = DeepResearchPipeline(config=cfg)
    pipeline.memory.clear()
    try:
        report = await pipeline.run(req.question, enable_red_blue=req.enable_red_blue)
        return report.model_dump()
    finally:
        pipeline.memory.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve DeepResearch Multi-Agent Web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
