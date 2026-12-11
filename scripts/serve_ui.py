"""FastAPI interactive workbench with live SSE streaming for DeepResearch Multi-Agent."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel
import uvicorn

from deepresearch.config import load_config, load_dotenv_file
from deepresearch.pipeline import DeepResearchPipeline

app = FastAPI(title="DeepResearch Multi-Agent Workbench")

_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>DeepResearch Multi-Agent 本地控制台</title>
<style>
  :root {
    --bg: #0b1120; --card: #131c31; --card2: #0f172a; --border: #24324a;
    --text: #e2e8f0; --muted: #94a3b8; --accent: #38bdf8; --ok: #22c55e;
    --warn: #f59e0b; --err: #ef4444; --purple: #a78bfa;
  }
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, "Segoe UI", "PingFang SC", sans-serif; margin: 0; background: var(--bg); color: var(--text); }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 24px 18px 60px; }
  header { display: flex; justify-content: space-between; align-items: flex-end; gap: 16px; flex-wrap: wrap; margin-bottom: 16px; }
  h1 { margin: 0; font-size: 24px; color: var(--accent); letter-spacing: -0.3px; }
  .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; margin-top: 14px; }
  .row { display: flex; gap: 10px; flex-wrap: wrap; align-items: center; }
  input[type=text], select { padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border); background: var(--card2); color: var(--text); font-size: 14px; }
  input[type=text] { flex: 1; min-width: 280px; }
  button { padding: 10px 18px; border-radius: 8px; border: none; background: #0284c7; color: #fff; font-weight: 600; cursor: pointer; font-size: 14px; }
  button:hover { background: #0369a1; }
  button:disabled { opacity: 0.5; cursor: wait; }
  .presets { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 10px; align-items: center; }
  .chip { background: var(--card2); border: 1px solid var(--border); color: var(--muted); padding: 4px 10px; border-radius: 999px; font-size: 12px; cursor: pointer; }
  .chip:hover { border-color: var(--accent); color: var(--text); }
  .stepper { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-top: 14px; }
  .step { background: var(--card2); border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 12px; color: var(--muted); transition: all 0.2s; }
  .step.active { border-color: var(--accent); color: var(--text); box-shadow: 0 0 0 1px rgba(56,189,248,0.3); }
  .step.done { border-color: var(--ok); color: #bbf7d0; }
  .step b { display: block; font-size: 13px; margin-bottom: 2px; }
  .status-line { margin-top: 10px; font-size: 13px; color: var(--accent); min-height: 20px; }
  .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 10px; margin-top: 14px; }
  .metric { background: var(--card); border: 1px solid var(--border); padding: 12px; border-radius: 10px; }
  .metric span { font-size: 12px; color: var(--muted); }
  .metric b { display: block; font-size: 20px; margin-top: 4px; color: var(--accent); }
  .tabs { display: flex; gap: 8px; flex-wrap: wrap; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 14px; }
  .tab { background: var(--card2); border: 1px solid var(--border); color: var(--muted); padding: 7px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; font-weight: 500; }
  .tab.active { background: #0284c7; border-color: #0284c7; color: #fff; }
  .dag-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 10px; }
  .node { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }
  .node.running { border-color: var(--accent); }
  .node.completed { border-color: var(--ok); }
  .node.failed { border-color: var(--err); }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; background: #1e293b; color: var(--muted); }
  .badge.ok { background: rgba(34,197,94,0.15); color: #4ade80; }
  .badge.run { background: rgba(56,189,248,0.15); color: #38bdf8; }
  .badge.warn { background: rgba(245,158,11,0.15); color: #fbbf24; }
  .badge.err { background: rgba(239,68,68,0.15); color: #f87171; }
  .cite { background: rgba(56,189,248,0.15); color: #38bdf8; padding: 1px 6px; border-radius: 4px; font-size: 12px; font-weight: 600; }
  .md-body { line-height: 1.7; font-size: 15px; }
  .md-body h1, .md-body h2, .md-body h3 { color: #f8fafc; margin-top: 18px; margin-bottom: 8px; }
  .md-body h2 { border-bottom: 1px solid var(--border); padding-bottom: 4px; font-size: 18px; }
  .md-body ul { padding-left: 20px; }
  .md-body li { margin-bottom: 6px; }
  .md-body a { color: var(--accent); text-decoration: none; }
  .diff-box { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12.5px; background: #020617; border: 1px solid var(--border); border-radius: 8px; padding: 12px; overflow-x: auto; }
  .diff-add { color: #4ade80; background: rgba(34,197,94,0.08); display: block; }
  .diff-del { color: #f87171; background: rgba(239,68,68,0.08); display: block; }
  .diff-hdr { color: #38bdf8; display: block; }
  .diff-ctx { color: #94a3b8; display: block; }
  .split { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 12px; }
  @media (max-width: 820px) { .stepper { grid-template-columns: 1fr; } .split { grid-template-columns: 1fr; } }
  .timeline-item { display: flex; gap: 10px; padding: 8px 10px; border-left: 2px solid var(--border); margin-left: 6px; font-size: 13px; }
  .timeline-item b { color: var(--accent); min-width: 58px; font-family: ui-monospace, monospace; }
  .ev-card { background: var(--card2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 10px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>🔬 DeepResearch Multi-Agent 本地交互工作台</h1>
      <div class="sub">DAG 任务规划 → 并发多源检索 → 共享向量记忆与三级压缩 → 语义 NLI 门禁 → Red-Blue 对抗审查</div>
    </div>
    <div id="envBadges" class="row"></div>
  </header>

  <div class="card">
    <div class="row">
      <input id="q" type="text" value="How does Group Relative Policy Optimization (GRPO) differ from PPO?" placeholder="输入你的研究问题（中英文均可）..." />
      <select id="cfg"></select>
      <label style="font-size:13px;color:var(--muted)"><input id="rb" type="checkbox" checked /> Red-Blue 审查</label>
      <label style="font-size:13px;color:var(--muted)"><input id="nli" type="checkbox" checked /> 语义 NLI 门禁</label>
      <button id="go" onclick="startStream()">开始深度研究</button>
    </div>
    <div class="presets">
      <span style="font-size:12px;color:var(--muted)">示例问题：</span>
      <span class="chip" onclick="setQ('How does Retrieval-Augmented Generation (RAG) reduce hallucinations in Large Language Models?')">RAG 如何减少大模型幻觉</span>
      <span class="chip" onclick="setQ('How does Group Relative Policy Optimization (GRPO) differ from PPO?')">GRPO 与 PPO 的区别</span>
      <span class="chip" onclick="setQ('How does DAG planning with Semaphore concurrency improve DeepResearch efficiency?')">DAG + Semaphore 并发优化（离线示例）</span>
    </div>

    <div class="stepper">
      <div class="step" id="st1"><b>1. DAG 规划</b>拆分子任务与依赖</div>
      <div class="step" id="st2"><b>2. 并发检索</b>Wiki + arXiv / BM25</div>
      <div class="step" id="st3"><b>3. 压缩撰写</b>记忆去重 + 三级压缩</div>
      <div class="step" id="st4"><b>4. 门禁核验</b>结构 + 语义 NLI / 返工</div>
      <div class="step" id="st5"><b>5. 红蓝对抗</b>审查修复 + 章节润色</div>
    </div>
    <div class="status-line" id="status">就绪：输入问题后点击「开始深度研究」，将实时推送全流程进度。</div>
  </div>

  <div id="liveDagWrap" class="card" style="display:none">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
      <strong style="font-size:14px;">🗺️ 实时 DAG 子任务状态</strong>
      <span id="goalText" style="font-size:12px;color:var(--muted)"></span>
    </div>
    <div id="liveDag" class="dag-grid"></div>
  </div>

  <div id="metrics" class="metrics" style="display:none"></div>

  <div id="resultCard" class="card" style="display:none">
    <div class="tabs">
      <div class="tab active" onclick="showTab('report', this)">📄 最终研究报告</div>
      <div class="tab" onclick="showTab('diff', this)">⚔️ Red-Blue 审查与 Diff</div>
      <div class="tab" onclick="showTab('dag', this)">🗺️ DAG 子任务详情</div>
      <div class="tab" onclick="showTab('evidences', this)">📚 检索证据库</div>
      <div class="tab" onclick="showTab('timeline', this)">⏱️ 全流程时间线</div>
    </div>
    <div id="panel"></div>
  </div>
</div>

<script>
let liveEvents = [];
let taskMap = {};
let finalReport = null;
let es = null;

function setQ(text) { document.getElementById('q').value = text; }

function esc(s) {
  return String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function renderMd(md) {
  const lines = String(md || '').split('\\n');
  let html = '';
  let inList = false;
  for (const raw of lines) {
    const line = raw.trimEnd();
    if (!line.trim()) {
      if (inList) { html += '</ul>'; inList = false; }
      continue;
    }
    let fmt = esc(line)
      .replace(/\\*\\*(.+?)\\*\\*/g, '<strong>$1</strong>')
      .replace(/\\*(.+?)\\*/g, '<em>$1</em>')
      .replace(/\\[([^\\]]+)\\]\\((https?:\\/\\/[^)]+)\\)/g, '<a href="$2" target="_blank">$1</a>')
      .replace(/\\[(E\\d+|A\\d+)\\]/g, '<span class="cite">[$1]</span>');
    if (line.startsWith('### ')) {
      if (inList) { html += '</ul>'; inList = false; }
      html += `<h3>${fmt.slice(4)}</h3>`;
    } else if (line.startsWith('## ')) {
      if (inList) { html += '</ul>'; inList = false; }
      html += `<h2>${fmt.slice(3)}</h2>`;
    } else if (line.startsWith('# ')) {
      if (inList) { html += '</ul>'; inList = false; }
      html += `<h1>${fmt.slice(2)}</h1>`;
    } else if (line.startsWith('- ') || line.startsWith('* ')) {
      if (!inList) { html += '<ul>'; inList = true; }
      html += `<li>${fmt.slice(2)}</li>`;
    } else {
      if (inList) { html += '</ul>'; inList = false; }
      html += `<p>${fmt}</p>`;
    }
  }
  if (inList) html += '</ul>';
  return `<div class="md-body">${html}</div>`;
}

function setStepper(stageNum, allDone=false) {
  for (let i = 1; i <= 5; i++) {
    const el = document.getElementById('st' + i);
    el.classList.remove('active', 'done');
    if (allDone || i < stageNum) el.classList.add('done');
    else if (i === stageNum) el.classList.add('active');
  }
}

function renderTaskGrid(containerId) {
  const tasks = Object.values(taskMap);
  const el = document.getElementById(containerId);
  if (!el) return;
  el.innerHTML = tasks.map(t => {
    const cls = t.status || 'pending';
    const bCls = cls === 'completed' ? 'ok' : (cls === 'running' ? 'run' : (cls === 'failed' ? 'err' : ''));
    const deps = (t.depends_on && t.depends_on.length) ? `依赖: ${t.depends_on.join(', ')}` : '无依赖（并发启动）';
    const evs = (t.evidence_ids && t.evidence_ids.length) ? t.evidence_ids.map(e => `<span class="cite">${esc(e)}</span>`).join(' ') : '<span style="color:var(--muted)">暂无新入库</span>';
    return `<div class="node ${cls}">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
        <strong>${esc(t.task_id)} · ${esc(t.title)}</strong>
        <span class="badge ${bCls}">${esc(cls)}</span>
      </div>
      <div style="font-size:12px;color:var(--muted);margin:6px 0;">${esc(deps)}</div>
      <div style="font-size:12px;color:#cbd5e1;margin-bottom:6px;">检索词：<code>${esc(t.query)}</code></div>
      <div style="font-size:12px;">证据：${evs}</div>
      ${t.summary ? `<div style="font-size:12px;color:#94a3b8;margin-top:8px;border-top:1px solid var(--border);padding-top:6px;">${esc(t.summary.slice(0, 180))}${t.summary.length > 180 ? '...' : ''}</div>` : ''}
    </div>`;
  }).join('');
}

function showTab(name, tabEl) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  if (tabEl) tabEl.classList.add('active');
  const p = document.getElementById('panel');
  if (!finalReport) return;

  if (name === 'report') {
    p.innerHTML = renderMd(finalReport.markdown_report);
  } else if (name === 'diff') {
    const findingsHtml = (finalReport.red_findings && finalReport.red_findings.length)
      ? finalReport.red_findings.map(f => `<div class="ev-card">
          <span class="badge err">${esc(f.severity)}</span>
          <span class="badge warn">${esc(f.suggested_action)}</span>
          <strong style="margin-left:6px">${esc(f.finding_id)} (${esc(f.target_claim_id || '-')})</strong>
          <div style="font-size:13px;margin-top:6px;">${esc(f.description)}</div>
        </div>`).join('')
      : '<div style="color:var(--ok);font-size:13px;margin-bottom:10px;">✅ Red Agent 未发现需要修正的无据断言。</div>';
    const diffLines = (finalReport.red_blue_diff || '(审查前后文本无差异)').split('\\n').map(l => {
      if (l.startsWith('+++') || l.startsWith('---') || l.startsWith('@@')) return `<span class="diff-hdr">${esc(l)}</span>`;
      if (l.startsWith('+')) return `<span class="diff-add">${esc(l)}</span>`;
      if (l.startsWith('-')) return `<span class="diff-del">${esc(l)}</span>`;
      return `<span class="diff-ctx">${esc(l)}</span>`;
    }).join('');
    p.innerHTML = `
      <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:10px;">
        <h3 style="margin:0">Red-Blue 审查发现（${finalReport.red_findings_before} → ${finalReport.red_findings_after}）</h3>
        ${finalReport.red_model_used ? `<span class="badge err">Red 模型: ${esc(finalReport.red_model_used)}</span>` : ''}
        ${finalReport.blue_model_used ? `<span class="badge run">Blue 模型: ${esc(finalReport.blue_model_used)}</span>` : ''}
      </div>
      ${findingsHtml}
      <h3>Unified Diff（审查前 vs 审查后）</h3>
      <div class="diff-box">${diffLines}</div>
      <div class="split">
        <div class="ev-card"><h4>审查前初稿</h4>${renderMd(finalReport.report_before_review)}</div>
        <div class="ev-card"><h4>审查并润色后终稿</h4>${renderMd(finalReport.markdown_report)}</div>
      </div>`;
  } else if (name === 'dag') {
    p.innerHTML = '<div id="tabDag" class="dag-grid"></div>';
    renderTaskGrid('tabDag');
  } else if (name === 'evidences') {
    p.innerHTML = (finalReport.evidences || []).map(ev => {
      const src = ev.normalized_url.includes('arxiv.org') ? 'arXiv' : (ev.normalized_url.includes('wikipedia.org') ? 'Wikipedia' : 'Local Corpus');
      return `<div class="ev-card">
        <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
          <div><span class="cite">[${esc(ev.evidence_id)}]</span> <strong>${esc(ev.title)}</strong> <span class="badge run">${src}</span></div>
          <span style="font-size:12px;color:var(--muted)">来自 ${esc(ev.task_id)} · score=${ev.score}</span>
        </div>
        <div style="font-size:12px;margin:6px 0;"><a href="${esc(ev.normalized_url)}" target="_blank" style="color:var(--accent)">${esc(ev.normalized_url)}</a></div>
        <div style="font-size:13px;color:#cbd5e1;line-height:1.5;">${esc(ev.snippet)}</div>
      </div>`;
    }).join('') || '<div style="color:var(--muted)">暂无检索到的证据。</div>';
  } else if (name === 'timeline') {
    const items = liveEvents.map(ev => `<div class="timeline-item"><b>+${ev.elapsed ?? 0}s</b><div><span class="badge">${esc(ev.type)}</span> ${esc(ev.label || ev.detail || JSON.stringify(ev))}</div></div>`).join('');
    const traces = (finalReport.traces || []).map(t => `<div class="timeline-item"><b>${esc(t.agent)}</b><div><span class="badge ok">${esc(t.step)}</span> ${esc(t.detail)}</div></div>`).join('');
    p.innerHTML = `<h3>实时流事件</h3>${items}<h3>Agent 内部 Trace</h3>${traces}`;
  }
}

async function loadConfigs() {
  const res = await fetch('/api/configs');
  const data = await res.json();
  const sel = document.getElementById('cfg');
  sel.innerHTML = data.configs.map(c => `<option value="${c.path}" ${c.recommended ? 'selected' : ''}>${c.label}</option>`).join('');
  document.getElementById('envBadges').innerHTML = data.env_status.map(e =>
    `<span class="badge ${e.ready ? 'ok' : 'warn'}">${e.name}: ${e.ready ? '已配置' : '未配置'}</span>`
  ).join('');
}

function startStream() {
  if (es) { es.close(); es = null; }
  const q = document.getElementById('q').value.trim();
  if (!q) return;
  const cfg = document.getElementById('cfg').value;
  const rb = document.getElementById('rb').checked;
  const nli = document.getElementById('nli').checked;

  liveEvents = [];
  taskMap = {};
  finalReport = null;
  document.getElementById('go').disabled = true;
  document.getElementById('metrics').style.display = 'none';
  document.getElementById('resultCard').style.display = 'none';
  document.getElementById('liveDagWrap').style.display = 'block';
  document.getElementById('liveDag').innerHTML = '<div style="color:var(--muted);font-size:13px;">等待 Planner 生成 DAG 任务图...</div>';
  setStepper(1, false);
  document.getElementById('status').textContent = '已连接 SSE 流，启动多智能体流水线...';

  const url = `/api/research/stream?question=${encodeURIComponent(q)}&config_path=${encodeURIComponent(cfg)}&enable_red_blue=${rb}&enable_semantic_verify=${nli}`;
  es = new EventSource(url);
  es.onmessage = (msg) => {
    const ev = JSON.parse(msg.data);
    liveEvents.push(ev);
    if (ev.type === 'stage') {
      setStepper(ev.stage, false);
      document.getElementById('status').textContent = `[+${ev.elapsed}s] ${ev.label}`;
    } else if (ev.type === 'plan_ready') {
      document.getElementById('goalText').textContent = ev.research_goal || '';
      taskMap = {};
      (ev.tasks || []).forEach(t => { taskMap[t.task_id] = t; });
      renderTaskGrid('liveDag');
    } else if (ev.type === 'task_update') {
      taskMap[ev.task.task_id] = ev.task;
      renderTaskGrid('liveDag');
    } else if (ev.type === 'rework') {
      document.getElementById('status').textContent = `[+${ev.elapsed}s] ${ev.label}`;
    } else if (ev.type === 'red_blue_done') {
      document.getElementById('status').textContent = `[+${ev.elapsed}s] Red-Blue 第 ${ev.round} 轮修复 ${ev.findings} 个问题并润色完成`;
    } else if (ev.type === 'complete') {
      es.close(); es = null;
      finalReport = ev.report;
      (finalReport.tasks || []).forEach(t => { taskMap[t.task_id] = t; });
      renderTaskGrid('liveDag');
      setStepper(5, true);
      document.getElementById('status').textContent = `✅ 全流程完成！总耗时 ${finalReport.latency_seconds}s`;
      document.getElementById('go').disabled = false;

      const m = document.getElementById('metrics');
      m.style.display = 'grid';
      const v = finalReport.verification;
      m.innerHTML = `
        <div class="metric"><span>引用门禁</span><b style="color:${v.passed ? 'var(--ok)' : 'var(--err)'}">${v.passed ? 'PASS' : 'FAIL'} (${(v.citation_support_rate*100).toFixed(0)}%)</b></div>
        <div class="metric"><span>Claim 溯源</span><b>${v.grounded_claims} / ${v.total_claims}</b></div>
        <div class="metric"><span>入库证据数</span><b>${finalReport.evidences.length}</b></div>
        <div class="metric"><span>Red-Blue 修复</span><b>${finalReport.red_findings_before} → ${finalReport.red_findings_after}</b></div>
        <div class="metric"><span>Token 消耗</span><b>${(finalReport.total_prompt_tokens + finalReport.total_completion_tokens).toLocaleString()}</b></div>
        <div class="metric"><span>端到端耗时</span><b>${finalReport.latency_seconds}s</b></div>
      `;
      document.getElementById('resultCard').style.display = 'block';
      showTab('report', document.querySelector('.tab'));
    } else if (ev.type === 'error') {
      es.close(); es = null;
      document.getElementById('status').textContent = '❌ 执行出错：' + ev.message;
      document.getElementById('go').disabled = false;
    }
  };
  es.onerror = () => {
    if (es) { es.close(); es = null; }
    if (!finalReport) {
      document.getElementById('status').textContent = '⚠️ SSE 连接中断或执行超时，请查看终端日志。';
      document.getElementById('go').disabled = false;
    }
  };
}

loadConfigs();
</script>
</body>
</html>"""


class ResearchRequest(BaseModel):
    question: str
    config_path: str = "configs/default.yaml"
    enable_red_blue: bool = True
    enable_semantic_verify: bool = True


@app.get("/", response_class=HTMLResponse)
async def index() -> str:
    return _HTML


@app.get("/api/configs")
async def api_configs():
    load_dotenv_file()
    has_qwen = bool(os.getenv("QWEN_API_KEY", "").strip())
    has_ds = bool(os.getenv("DEEPSEEK_API_KEY", "").strip())
    has_both = has_qwen and has_ds
    configs = [
        {"path": "configs/heterogeneous_adversarial.yaml", "label": "异构红蓝对抗：Qwen × DeepSeek + Wiki/arXiv + Qwen3.7 向量/重排", "recommended": has_both},
        {"path": "configs/qwen_hybrid.yaml", "label": "Qwen 强弱混合 + Wiki/arXiv + Qwen3.7 向量/重排", "recommended": has_qwen and not has_both},
        {"path": "configs/deepseek_multi.yaml", "label": "DeepSeek + Wiki/arXiv 并发多源", "recommended": (not has_qwen) and has_ds},
        {"path": "configs/default.yaml", "label": "离线 Mock + 本地 BM25（零成本秒级演示）", "recommended": (not has_qwen) and (not has_ds)},
    ]
    return {
        "configs": configs,
        "env_status": [
            {"name": "QWEN_API_KEY", "ready": has_qwen},
            {"name": "DEEPSEEK_API_KEY", "ready": has_ds},
        ],
    }


@app.post("/api/research")
async def api_research(req: ResearchRequest):
    cfg = load_config(Path(req.config_path))
    cfg.orchestrator.enable_semantic_verify = req.enable_semantic_verify
    pipeline = DeepResearchPipeline(config=cfg)
    pipeline.memory.clear()
    try:
        report = await pipeline.run(req.question, enable_red_blue=req.enable_red_blue)
        return report.model_dump()
    finally:
        pipeline.memory.close()


@app.get("/api/research/stream")
async def api_research_stream(
    question: str = Query(...),
    config_path: str = Query("configs/default.yaml"),
    enable_red_blue: bool = Query(True),
    enable_semantic_verify: bool = Query(True),
):
    queue: asyncio.Queue[dict | None] = asyncio.Queue()

    async def _runner() -> None:
        cfg = load_config(Path(config_path))
        cfg.orchestrator.enable_semantic_verify = enable_semantic_verify
        pipeline = DeepResearchPipeline(config=cfg)
        pipeline.memory.clear()
        try:
            await pipeline.run(
                question,
                enable_red_blue=enable_red_blue,
                on_event=lambda ev: queue.put_nowait(ev),
            )
        except Exception as exc:
            await queue.put({"type": "error", "message": str(exc)})
        finally:
            pipeline.memory.close()
            await queue.put(None)

    async def _event_gen():
        task = asyncio.create_task(_runner())
        try:
            while True:
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=10.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                if item is None:
                    break
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(_event_gen(), media_type="text/event-stream")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve DeepResearch Multi-Agent Web UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)
