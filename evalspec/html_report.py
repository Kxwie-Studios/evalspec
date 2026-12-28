import html
import json
import re
from dataclasses import asdict
from typing import Any

from .diff import DiffReport
from .models import MatrixResult, SuiteResult

_PLACEHOLDER_RE = re.compile(r"__(TITLE|MODE|PAYLOAD_JSON)__")

_HTML_SHELL = """<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>evalspec - __TITLE__</title>
<style>
:root{--bg:#08090a;--elev:#0f1115;--card:rgba(255,255,255,.028);--card-h:rgba(255,255,255,.055);--bd:rgba(255,255,255,.09);--bd-h:rgba(255,255,255,.2);--ink:#f3f4f6;--ink2:#9ba1ae;--ink3:#6e7585;--ok:#34d399;--warn:#f59e0b;--bad:#f87171;--info:#60a5fa;--purple:#a78bfa;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;--sans:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
[data-theme="light"]{--bg:#f8f9fb;--elev:#ffffff;--card:#ffffff;--card-h:#f2f4f8;--bd:rgba(15,17,21,.1);--bd-h:rgba(15,17,21,.22);--ink:#0f1115;--ink2:#4b5262;--ink3:#697284;--ok:#059669;--warn:#d97706;--bad:#dc2626;--info:#2563eb;--purple:#7c3aed}
*{box-sizing:border-box}html,body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:14px;line-height:1.5;-webkit-font-smoothing:antialiased}
button,input,select{font:inherit;color:inherit}button{cursor:pointer}
.top{position:sticky;top:0;z-index:20;display:flex;align-items:center;justify-content:space-between;gap:12px;padding:10px 20px;background:color-mix(in srgb,var(--bg) 86%,transparent);backdrop-filter:blur(14px);border-bottom:1px solid var(--bd);flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:10px;font-weight:600;letter-spacing:-.02em}
.ver{font-family:var(--mono);font-size:11px;padding:2px 7px;border-radius:999px;border:1px solid var(--bd);color:var(--ink2)}
.btn{height:30px;padding:0 10px;border-radius:8px;border:1px solid var(--bd);background:var(--card);color:var(--ink);font-size:12px;font-weight:500;display:inline-flex;align-items:center;gap:6px}
.btn:hover{border-color:var(--bd-h);background:var(--card-h)}
.btn.active{background:color-mix(in srgb,var(--ink) 12%,transparent);border-color:var(--bd-h)}
.wrap{max-width:1320px;margin:0 auto;padding:18px 20px 54px;display:grid;gap:16px}
.kpis{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:10px}
.kpi{border:1px solid var(--bd);border-radius:11px;background:var(--card);padding:12px 14px}
.kpi .k{font-size:11px;color:var(--ink3);display:block;text-transform:uppercase;letter-spacing:.04em}
.kpi .v{font-family:var(--mono);font-size:20px;font-weight:600;margin-top:3px;display:block}
.kpi .s{font-family:var(--mono);font-size:11px;color:var(--ink2)}
.card{border:1px solid var(--bd);border-radius:12px;background:var(--card);padding:15px 16px}
.card-head{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:12px;flex-wrap:wrap}
.card-title{margin:0;font-size:13.5px;font-weight:600}
.muted{color:var(--ink3);font-size:12px}.mono{font-family:var(--mono)}
.bar{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.search{height:30px;padding:0 10px;border-radius:8px;border:1px solid var(--bd);background:var(--elev);font-size:12px;min-width:220px}
.pill{font-family:var(--mono);font-size:11px;padding:2px 8px;border-radius:6px;border:1px solid var(--bd);color:var(--ink2);display:inline-flex;align-items:center;gap:4px}
.pill.ok{color:var(--ok);border-color:color-mix(in srgb,var(--ok) 40%,transparent)}
.pill.bad{color:var(--bad);border-color:color-mix(in srgb,var(--bad) 40%,transparent)}
.pill.warn{color:var(--warn);border-color:color-mix(in srgb,var(--warn) 40%,transparent)}
.pill.info{color:var(--info);border-color:color-mix(in srgb,var(--info) 40%,transparent)}
.pill.purple{color:var(--purple);border-color:color-mix(in srgb,var(--purple) 40%,transparent)}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th{text-align:left;font-size:11px;font-weight:600;color:var(--ink3);padding:8px 10px;border-bottom:1px solid var(--bd);font-family:var(--mono)}
td{padding:8px 10px;border-bottom:1px solid var(--bd);vertical-align:top}
tr.case-row{cursor:pointer}tr.case-row:hover{background:var(--card-h)}
.drawer{background:var(--elev);padding:12px 14px;border-radius:9px;border:1px solid var(--bd);margin:6px 0}
.pre{font-family:var(--mono);font-size:11.5px;white-space:pre-wrap;word-break:break-word;background:var(--bg);border:1px solid var(--bd);border-radius:8px;padding:10px;max-height:240px;overflow:auto;color:var(--ink2);margin:6px 0}
.trace-step{border-left:2px solid var(--bd-h);padding:4px 0 6px 10px;margin:6px 0}
.split{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.chart-svg{width:100%;height:auto;display:block}
@media(max-width:980px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.split{grid-template-columns:1fr}}
</style>
</head>
<body>
<header class="top">
  <div class="brand">
    <span>evalspec</span>
    <span class="ver" id="mode-badge">__MODE__</span>
    <span class="muted mono" id="suite-subtitle"></span>
  </div>
  <div class="bar">
    <button type="button" class="btn" id="export-json">Export JSON</button>
    <button type="button" class="btn" id="theme-btn">Theme</button>
  </div>
</header>
<main class="wrap" id="app"></main>
<script>
const MODE = "__MODE__";
const DATA = __PAYLOAD_JSON__;
const el = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct = n => `${(Number(n || 0) * 100).toFixed(1)}%`;
const usd = n => `$${Number(n || 0).toFixed(5)}`;

el("theme-btn").onclick = () => {
  const cur = document.documentElement.getAttribute("data-theme");
  document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
};
el("export-json").onclick = () => {
  const a = document.createElement("a");
  const blob = new Blob([JSON.stringify(DATA, null, 2)], { type: "application/json" });
  a.href = URL.createObjectURL(blob);
  a.download = `evalspec-${MODE}.json`;
  a.click();
  URL.revokeObjectURL(a.href);
};

const ui = { filter: "all", tag: "all", query: "", expanded: new Set() };

function renderRunChart(cases) {
  if (!cases.length) return "";
  const maxLat = Math.max(...cases.map(c => Number(c.avg_latency_ms || 0)), 1);
  const W = 960, rowH = 26, padL = 230, padR = 120, H = cases.length * rowH + 22;
  const pw = W - padL - padR;
  const rows = cases.map((c, i) => {
    const y = 10 + i * rowH;
    const w = Math.max(4, (Number(c.avg_latency_ms || 0) / maxLat) * pw);
    const col = c.passed ? "#34d399" : c.pass_at_k ? "#f59e0b" : "#f87171";
    const lbl = c.id.length > 28 ? c.id.slice(0, 27) + "..." : c.id;
    return `<text x="6" y="${y+15}" fill="var(--ink2)" font-family="var(--mono)" font-size="11">${esc(lbl)}</text>
      <rect x="${padL}" y="${y+5}" width="${w.toFixed(1)}" height="14" rx="4" fill="${col}" fill-opacity="0.78"/>
      <text x="${(padL+w+8).toFixed(1)}" y="${y+15}" fill="var(--ink3)" font-family="var(--mono)" font-size="10.5">${Number(c.avg_latency_ms||0).toFixed(1)}ms · ${pct(c.pass_rate)}</text>`;
  }).join("");
  return `<svg class="chart-svg" viewBox="0 0 ${W} ${H}">${rows}</svg>`;
}

function renderTrialBlock(tr) {
  const traceSteps = Array.isArray(tr.trace) && tr.trace.length > 1
    ? `<div style="margin:6px 0"><div class="muted mono" style="margin-bottom:4px">Turn-by-turn trace</div>` +
      tr.trace.map(st => `<div class="trace-step">
        <div class="bar"><span class="pill purple">Turn ${st.turn}</span><span class="pill">${Number(st.latency_ms||0).toFixed(1)}ms</span><span class="pill">${(st.prompt_tokens||0)+(st.completion_tokens||0)} tok</span></div>
        ${(st.tool_calls||[]).length ? `<div class="bar" style="margin-top:4px">${st.tool_calls.map(tc => `<span class="pill info">${esc(tc.name)}(${esc(JSON.stringify(tc.arguments||{}))})</span>`).join("")}</div>` : ""}
        ${(st.tool_results||[]).map(trOut => `<div class="pre">tool:${esc(trOut.name)} -> ${esc(trOut.output)}</div>`).join("")}
        ${st.content ? `<div class="pre">${esc(st.content)}</div>` : ""}
      </div>`).join("") + `</div>`
    : `<div class="pre">${esc(tr.output || tr.output_preview || "(empty)")}</div>`;

  return `<div style="margin-bottom:10px">
    <div class="bar" style="margin-bottom:6px">
      <span class="pill ${tr.passed?"ok":"bad"}">Trial #${tr.trial} ${tr.passed?"PASS":"FAIL"}</span>
      <span class="pill">${Number(tr.latency_ms||0).toFixed(1)}ms</span>
      <span class="pill">${tr.total_tokens} tok</span>
      ${tr.turns > 1 ? `<span class="pill purple">${tr.turns} turns</span>` : ""}
      ${tr.cached ? `<span class="pill info">cached</span>` : ""}
      ${tr.error ? `<span class="pill bad">error: ${esc(tr.error)}</span>` : ""}
    </div>
    ${(tr.tool_calls||[]).length ? `<div class="bar" style="margin-bottom:6px">${tr.tool_calls.map(tc => `<span class="pill info">${esc(tc.name)}(${esc(JSON.stringify(tc.arguments||{}))})</span>`).join("")}</div>` : ""}
    ${traceSteps}
    <table><thead><tr><th>GRADER</th><th>RESULT</th><th>DETAIL</th></tr></thead><tbody>
      ${(tr.assertions||[]).map(a => `<tr><td class="mono">${esc(a.grader)}</td><td><span class="pill ${a.passed?"ok":"bad"}">${a.passed?"PASS":"FAIL"}${a.score!==undefined?` (${a.score})`:""}</span></td><td class="mono muted">${esc(a.detail)}</td></tr>`).join("")}
    </tbody></table>
  </div>`;
}

function mountRunShell() {
  const r = DATA;
  el("suite-subtitle").textContent = `${r.suite} · ${r.provider}/${r.model}`;
  const allTags = ["all", ...new Set((r.cases || []).flatMap(c => c.tags || []))];
  el("app").innerHTML = `
    <section class="kpis">
      <div class="kpi"><span class="k">Pass^${r.trials_per_case}</span><span class="v" style="color:${r.pass_rate>=0.9?"var(--ok)":r.pass_rate>=0.6?"var(--warn)":"var(--bad)"}">${pct(r.pass_rate)}</span><span class="s">${r.passed_cases}/${r.total_cases} cases</span></div>
      <div class="kpi"><span class="k">Mean Trial</span><span class="v">${pct(r.mean_trial_pass_rate ?? r.pass_rate)}</span><span class="s">Pass@${r.trials_per_case}: ${pct(r.pass_at_k_rate)}</span></div>
      <div class="kpi"><span class="k">Latency p50</span><span class="v">${Number(r.p50_latency_ms||0).toFixed(1)}ms</span><span class="s">p95 ${Number(r.p95_latency_ms||0).toFixed(1)}ms</span></div>
      <div class="kpi"><span class="k">Total Tokens</span><span class="v">${r.total_tokens}</span><span class="s">${r.prompt_tokens||0} in / ${r.completion_tokens||0} out</span></div>
      <div class="kpi"><span class="k">Est. Cost</span><span class="v">${usd(r.total_cost_usd)}</span><span class="s">USD${r.judge_cost_usd ? ` (judge ${usd(r.judge_cost_usd)})` : ""}</span></div>
      <div class="kpi"><span class="k">Reliability</span><span class="v">${r.error_trials||0} err</span><span class="s">${r.cached_trials||0} cached trials</span></div>
    </section>

    <section class="card">
      <div class="card-head"><h3 class="card-title">Case Latency &amp; Reliability Profile</h3><span class="muted">Green = Pass^k · Amber = Flaky (Pass@k) · Red = Fail</span></div>
      ${renderRunChart(r.cases || [])}
    </section>

    <section class="card">
      <div class="card-head">
        <div class="bar" id="filter-bar">
          <input class="search" id="q-inp" type="search" placeholder="Filter case id..." value="${esc(ui.query)}">
          ${["all","pass","fail","flaky"].map(f => `<button type="button" class="btn ${ui.filter===f?"active":""}" data-f="${f}">${f}</button>`).join("")}
        </div>
        <div class="bar" id="tag-bar">
          ${allTags.map(t => `<button type="button" class="btn ${ui.tag===t?"active":""}" data-t="${esc(t)}">${t==="all"?"all tags":"#"+esc(t)}</button>`).join("")}
        </div>
      </div>
      <table><thead><tr><th>CASE</th><th>STATUS</th><th>TRIAL RATE</th><th>LATENCY</th><th>TOKENS / COST</th><th>TAGS</th></tr></thead><tbody id="results-body"></tbody></table>
    </section>`;

  el("q-inp").addEventListener("input", e => { ui.query = e.target.value; updateRunRows(); });
  el("filter-bar").querySelectorAll("button[data-f]").forEach(b => b.onclick = () => {
    ui.filter = b.dataset.f;
    el("filter-bar").querySelectorAll("button[data-f]").forEach(x => x.classList.toggle("active", x.dataset.f === ui.filter));
    updateRunRows();
  });
  el("tag-bar").querySelectorAll("button[data-t]").forEach(b => b.onclick = () => {
    ui.tag = b.dataset.t;
    el("tag-bar").querySelectorAll("button[data-t]").forEach(x => x.classList.toggle("active", x.dataset.t === ui.tag));
    updateRunRows();
  });
  updateRunRows();
}

function updateRunRows() {
  const r = DATA;
  const filtered = (r.cases || []).filter(c => {
    if (ui.filter === "pass" && !c.passed) return false;
    if (ui.filter === "fail" && c.passed) return false;
    if (ui.filter === "flaky" && !(c.pass_at_k && !c.passed)) return false;
    if (ui.tag !== "all" && !(c.tags || []).includes(ui.tag)) return false;
    if (ui.query && !c.id.toLowerCase().includes(ui.query.toLowerCase())) return false;
    return true;
  });
  const body = el("results-body");
  body.innerHTML = filtered.map(c => {
    const open = ui.expanded.has(c.id);
    const badge = c.passed ? `<span class="pill ok">PASS</span>` : c.pass_at_k ? `<span class="pill warn">FLAKY</span>` : `<span class="pill bad">FAIL</span>`;
    return `<tr class="case-row" data-cid="${esc(c.id)}">
      <td class="mono" style="font-weight:600">${open?"▾ ":"▸ "}${esc(c.id)}</td>
      <td>${badge}</td>
      <td class="mono">${pct(c.pass_rate)}</td>
      <td class="mono">${Number(c.avg_latency_ms||0).toFixed(1)}ms</td>
      <td class="mono muted">${c.total_tokens} tok · ${usd(c.total_cost_usd)}</td>
      <td>${(c.tags||[]).map(t => `<span class="pill">${esc(t)}</span>`).join(" ")}</td>
    </tr>` + (open ? `<tr><td colspan="6"><div class="drawer">${(c.trials||[]).map(renderTrialBlock).join("")}</div></td></tr>` : "");
  }).join("");
  body.querySelectorAll("tr.case-row").forEach(tr => tr.onclick = () => {
    const id = tr.dataset.cid;
    if (ui.expanded.has(id)) ui.expanded.delete(id); else ui.expanded.add(id);
    updateRunRows();
  });
}

function mountDiffShell() {
  const { diff } = DATA;
  el("suite-subtitle").textContent = `${diff.suite} · ${diff.baseline_model} -> ${diff.candidate_model}`;
  el("app").innerHTML = `
    <section class="kpis">
      <div class="kpi"><span class="k">Pass Delta</span><span class="v" style="color:${diff.pass_rate_delta<0?"var(--bad)":diff.pass_rate_delta>0?"var(--ok)":"var(--ink)"}">${diff.pass_rate_delta>=0?"+":""}${pct(diff.pass_rate_delta)}</span><span class="s">${pct(diff.baseline_pass_rate)} -> ${pct(diff.candidate_pass_rate)}</span></div>
      <div class="kpi"><span class="k">Regressions</span><span class="v" style="color:${diff.regressions.length?"var(--bad)":"var(--ok)"}">${diff.regressions.length}</span><span class="s">${(diff.partial_regressions||[]).length} partial</span></div>
      <div class="kpi"><span class="k">Improvements</span><span class="v" style="color:var(--ok)">${diff.improvements.length}</span><span class="s">${(diff.partial_improvements||[]).length} partial</span></div>
      <div class="kpi"><span class="k">p50 Latency Δ</span><span class="v">${diff.p50_latency_delta_ms>=0?"+":""}${Number(diff.p50_latency_delta_ms||0).toFixed(1)}ms</span><span class="s">p=${Number(diff.mcnemar_p_value ?? 1).toFixed(4)}</span></div>
      <div class="kpi"><span class="k">Token Δ</span><span class="v">${diff.total_tokens_delta>=0?"+":""}${diff.total_tokens_delta}</span><span class="s">cost ${diff.total_cost_delta_usd>=0?"+":""}${usd(diff.total_cost_delta_usd)}</span></div>
      <div class="kpi"><span class="k">Suite Churn</span><span class="v">+${(diff.added_cases||[]).length} / -${(diff.removed_cases||[]).length}</span><span class="s">added / removed</span></div>
    </section>

    <section class="card">
      <div class="card-head">
        <div class="bar" id="filter-bar">
          <input class="search" id="q-inp" type="search" placeholder="Filter case id..." value="${esc(ui.query)}">
          ${["all","regressions","improvements","changed"].map(f => `<button type="button" class="btn ${ui.filter===f?"active":""}" data-f="${f}">${f}</button>`).join("")}
        </div>
        <span class="muted">Click any case row for full multi-trial side-by-side comparison</span>
      </div>
      <table><thead><tr><th>CASE</th><th>STATUS</th><th>BASE RATE</th><th>CAND RATE</th><th>Δ LATENCY</th><th>Δ TOKENS</th></tr></thead><tbody id="results-body"></tbody></table>
    </section>`;

  el("q-inp").addEventListener("input", e => { ui.query = e.target.value; updateDiffRows(); });
  el("filter-bar").querySelectorAll("button[data-f]").forEach(b => b.onclick = () => {
    ui.filter = b.dataset.f;
    el("filter-bar").querySelectorAll("button[data-f]").forEach(x => x.classList.toggle("active", x.dataset.f === ui.filter));
    updateDiffRows();
  });
  updateDiffRows();
}

function updateDiffRows() {
  const { baseline, candidate, diff } = DATA;
  const bMap = Object.fromEntries((baseline.cases || []).map(c => [c.id, c]));
  const cMap = Object.fromEntries((candidate.cases || []).map(c => [c.id, c]));
  const deltas = (diff.case_deltas || []).filter(d => {
    if (ui.filter === "regressions" && d.status !== "regression" && d.status !== "partial_regression") return false;
    if (ui.filter === "improvements" && d.status !== "improvement" && d.status !== "partial_improvement") return false;
    if (ui.filter === "changed" && d.status.startsWith("unchanged")) return false;
    if (ui.query && !d.id.toLowerCase().includes(ui.query.toLowerCase())) return false;
    return true;
  });
  const badgeOf = st => {
    if (st === "regression") return `<span class="pill bad">REGRESSION</span>`;
    if (st === "partial_regression") return `<span class="pill warn">PARTIAL REG</span>`;
    if (st === "improvement" || st === "partial_improvement") return `<span class="pill ok">${esc(st.toUpperCase())}</span>`;
    if (st === "added") return `<span class="pill info">ADDED</span>`;
    if (st === "removed") return `<span class="pill purple">REMOVED</span>`;
    return `<span class="pill">${esc(st)}</span>`;
  };
  const renderSide = (label, caseObj) => {
    if (!caseObj) return `<div><div class="muted mono">${esc(label)}</div><div class="pre">(absent)</div></div>`;
    const trials = caseObj.trials || [];
    if (!trials.length) return `<div><div class="muted mono">${esc(label)}</div><div class="pre">(no trials)</div></div>`;
    return `<div><div class="muted mono" style="margin-bottom:6px">${esc(label)} (${trials.length} trial${trials.length===1?"":"s"})</div>${trials.map(renderTrialBlock).join("")}</div>`;
  };
  const body = el("results-body");
  body.innerHTML = deltas.map(d => {
    const open = ui.expanded.has(d.id);
    const bc = bMap[d.id], cc = cMap[d.id];
    return `<tr class="case-row" data-cid="${esc(d.id)}">
      <td class="mono" style="font-weight:600">${open?"▾ ":"▸ "}${esc(d.id)}</td>
      <td>${badgeOf(d.status)}</td>
      <td class="mono">${d.baseline_pass_rate===null?"-":pct(d.baseline_pass_rate)}</td>
      <td class="mono">${d.candidate_pass_rate===null?"-":pct(d.candidate_pass_rate)}</td>
      <td class="mono">${d.latency_delta_ms>=0?"+":""}${Number(d.latency_delta_ms||0).toFixed(1)}ms</td>
      <td class="mono">${d.tokens_delta>=0?"+":""}${d.tokens_delta}</td>
    </tr>` + (open ? `<tr><td colspan="6"><div class="drawer split">
      ${renderSide(`Baseline (${diff.baseline_model})`, bc)}
      ${renderSide(`Candidate (${diff.candidate_model})`, cc)}
    </div></td></tr>` : "");
  }).join("");
  body.querySelectorAll("tr.case-row").forEach(tr => tr.onclick = () => {
    const id = tr.dataset.cid;
    if (ui.expanded.has(id)) ui.expanded.delete(id); else ui.expanded.add(id);
    updateDiffRows();
  });
}

function renderMatrix() {
  const m = DATA;
  const entries = m.entries || [];
  el("suite-subtitle").textContent = `${m.suite} · ${entries.length} targets`;
  const maxCost = Math.max(...entries.map(e => Number(e.result.total_cost_usd || 0)), 0.00001);
  const W = 900, H = 260, padL = 64, padR = 40, padT = 20, padB = 38;
  const pw = W - padL - padR, ph = H - padT - padB;
  const dots = entries.map((e, idx) => {
    const r = e.result;
    const x = padL + (Number(r.total_cost_usd || 0) / maxCost) * pw;
    const y = padT + (1 - Number(r.pass_rate || 0)) * ph;
    const col = ["#34d399","#60a5fa","#a78bfa","#f59e0b","#f87171"][idx % 5];
    return `<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="6" fill="${col}"/>
      <text x="${(x+9).toFixed(1)}" y="${(y+4).toFixed(1)}" fill="var(--ink2)" font-family="var(--mono)" font-size="11">${esc(e.label)} (${pct(r.pass_rate)})</text>`;
  }).join("");
  const caseIds = [...new Set(entries.flatMap(e => (e.result.cases || []).map(c => c.id)))];
  el("app").innerHTML = `
    <section class="card">
      <div class="card-head"><h3 class="card-title">Cost vs. Pass^${m.trials_per_case} Pareto Plot</h3><span class="muted">Top-left = highest accuracy at lowest cost</span></div>
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}">
        <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${H-padB}" stroke="var(--bd-h)"/>
        <line x1="${padL}" y1="${H-padB}" x2="${W-padR}" y2="${H-padB}" stroke="var(--bd-h)"/>
        <text x="8" y="${padT+8}" fill="var(--ink3)" font-family="var(--mono)" font-size="10">100%</text>
        <text x="16" y="${H-padB}" fill="var(--ink3)" font-family="var(--mono)" font-size="10">0%</text>
        <text x="${W-padR-70}" y="${H-10}" fill="var(--ink3)" font-family="var(--mono)" font-size="10">Cost (USD)</text>
        ${dots}
      </svg>
    </section>
    <section class="card">
      <div class="card-head"><h3 class="card-title">Target Leaderboard</h3></div>
      <table><thead><tr><th>TARGET</th><th>PASS^${m.trials_per_case}</th><th>MEAN TRIAL</th><th>P50</th><th>TOKENS</th><th>COST</th></tr></thead><tbody>
        ${entries.map(e => {
          const r = e.result;
          return `<tr><td class="mono" style="font-weight:600">${esc(e.label)}</td><td class="mono">${pct(r.pass_rate)} (${r.passed_cases}/${r.total_cases})</td><td class="mono">${pct(r.mean_trial_pass_rate)}</td><td class="mono">${Number(r.p50_latency_ms||0).toFixed(1)}ms</td><td class="mono">${r.total_tokens}</td><td class="mono">${usd(r.total_cost_usd)}</td></tr>`;
        }).join("")}
      </tbody></table>
    </section>
    <section class="card">
      <div class="card-head"><h3 class="card-title">Per-Case Comparison</h3></div>
      <table><thead><tr><th>CASE</th>${entries.map(e => `<th>${esc(e.label)}</th>`).join("")}</tr></thead><tbody>
        ${caseIds.map(cid => `<tr><td class="mono">${esc(cid)}</td>${entries.map(e => {
          const c = (e.result.cases || []).find(x => x.id === cid);
          if (!c) return `<td class="muted">-</td>`;
          return `<td><span class="pill ${c.passed?"ok":c.pass_at_k?"warn":"bad"}">${pct(c.pass_rate)}</span></td>`;
        }).join("")}</tr>`).join("")}
      </tbody></table>
    </section>`;
}

if (MODE === "diff") mountDiffShell();
else if (MODE === "matrix") renderMatrix();
else mountRunShell();
</script>
</body>
</html>
"""


def _safe_json(obj: Any) -> str:
    return (
        json.dumps(obj, separators=(",", ":"))
        .replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _render_shell(title: str, mode: str, payload: Any) -> str:
    tokens = {
        "TITLE": html.escape(title, quote=True),
        "MODE": html.escape(mode, quote=True),
        "PAYLOAD_JSON": _safe_json(payload),
    }
    return _PLACEHOLDER_RE.sub(lambda m: tokens[m.group(1)], _HTML_SHELL)


def render_run_html(result: SuiteResult | dict[str, Any]) -> str:
    payload = result.to_dict() if isinstance(result, SuiteResult) else result
    title = f"Run: {payload.get('suite', 'suite')}"
    return _render_shell(title, "run", payload)


def render_diff_html(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    diff: DiffReport,
) -> str:
    payload = {"baseline": baseline, "candidate": candidate, "diff": asdict(diff)}
    title = f"Diff: {diff.suite}"
    return _render_shell(title, "diff", payload)


def render_matrix_html(matrix: MatrixResult | dict[str, Any]) -> str:
    payload = matrix.to_dict() if isinstance(matrix, MatrixResult) else matrix
    title = f"Matrix: {payload.get('suite', 'suite')}"
    return _render_shell(title, "matrix", payload)
