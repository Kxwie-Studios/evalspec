import html
import json
import re
from dataclasses import asdict
from typing import Any

from .diff import DiffReport
from .models import MatrixResult, SuiteResult

_PLACEHOLDER_RE = re.compile(r"__(TITLE|MODE|PAYLOAD_JSON)__")

_HTML_SHELL = r"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>evalspec - __TITLE__</title>
<style>
:root{
  --bg:#111317;--panel:#15181e;--surface:#1a1e26;--hover:#1f242e;--sel:#222a38;
  --line:#252a35;--line2:#313847;--ink:#d8dde7;--ink2:#929cae;--ink3:#636d80;
  --accent:#4c8bf5;--ok:#62b88f;--warn:#d19a66;--bad:#e06c75;--purple:#b48ead;
  --mono:"JetBrains Mono",Consolas,"Cascadia Mono",ui-monospace,monospace;
  --sans:"Segoe UI",Inter,-apple-system,sans-serif;
}
[data-theme="light"]{
  --bg:#f4f6f9;--panel:#ffffff;--surface:#eef1f6;--hover:#e7ebf2;--sel:#dde6f5;
  --line:#d5dce6;--line2:#bcc6d6;--ink:#131720;--ink2:#455066;--ink3:#6a768d;
  --accent:#2563eb;--ok:#059669;--warn:#b45309;--bad:#dc2626;--purple:#7c3aed;
}
*{box-sizing:border-box;scrollbar-width:thin;scrollbar-color:#2b313e transparent}
::-webkit-scrollbar{width:7px;height:7px}
::-webkit-scrollbar-track{background:transparent}
::-webkit-scrollbar-thumb{background:#2b313e}
::-webkit-scrollbar-thumb:hover{background:#3b4456}
html,body{margin:0;padding:0;height:100%;background:var(--bg);color:var(--ink);font-family:var(--sans);font-size:12px;line-height:1.4;overflow:hidden;-webkit-font-smoothing:antialiased}
button,input,select{font:inherit;color:inherit}
button{cursor:pointer}

.shell{display:grid;grid-template-rows:32px auto 1fr 22px;height:100vh}
.topbar{display:flex;align-items:center;justify-content:space-between;background:var(--panel);border-bottom:1px solid var(--line);padding:0 10px;gap:10px;user-select:none}
.brand-row{display:flex;align-items:center;gap:8px;min-width:0}
.brand-title{font-weight:600;font-size:12.5px;letter-spacing:-.01em}
.mode-tag{font-family:var(--mono);font-size:10px;padding:1px 5px;border:1px solid var(--line2);background:var(--surface);color:var(--accent);text-transform:uppercase}
.subtitle{font-family:var(--mono);font-size:11px;color:var(--ink2);white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.vsep{width:1px;height:14px;background:var(--line2);flex-shrink:0}
.toolbar{display:flex;align-items:center;gap:3px;flex-shrink:0}
.tb-btn{background:transparent;color:var(--ink2);border:1px solid transparent;padding:2px 8px;height:24px;font-size:11.5px;border-radius:2px;display:inline-flex;align-items:center;gap:5px}
.tb-btn:hover{background:var(--hover);color:var(--ink);border-color:var(--line)}
.tb-btn.active{background:var(--sel);color:var(--ink);border-color:var(--line2)}

.meta-strip{display:flex;align-items:center;gap:0;background:var(--bg);border-bottom:1px solid var(--line);overflow-x:auto;font-family:var(--mono);font-size:11px}
.meta-cell{padding:4px 12px;border-right:1px solid var(--line);white-space:nowrap;display:flex;align-items:baseline;gap:6px}
.meta-k{color:var(--ink3);font-size:10px;text-transform:uppercase;letter-spacing:.04em}
.meta-v{color:var(--ink);font-weight:600}
.meta-v.ok{color:var(--ok)}.meta-v.warn{color:var(--warn)}.meta-v.bad{color:var(--bad)}
.meta-sub{color:var(--ink3);font-size:10.5px}

.split-work{display:grid;grid-template-columns:310px 1fr;min-height:0}
.rail{background:var(--panel);border-right:1px solid var(--line);display:flex;flex-direction:column;min-height:0}
.rail-ctrl{padding:6px;border-bottom:1px solid var(--line);display:flex;flex-direction:column;gap:5px}
.inp{background:var(--bg);color:var(--ink);border:1px solid var(--line2);padding:3px 7px;font-family:var(--mono);font-size:11px;border-radius:2px;outline:none;width:100%}
.inp:focus{border-color:var(--accent)}
.btn-row{display:flex;gap:2px;flex-wrap:wrap}
.f-btn{background:transparent;border:1px solid var(--line);color:var(--ink2);padding:1px 6px;font-family:var(--mono);font-size:10.5px;border-radius:1px}
.f-btn:hover{background:var(--hover);color:var(--ink)}
.f-btn.active{background:var(--sel);color:var(--ink);border-color:var(--accent)}
.rail-list{flex:1;overflow-y:auto;min-height:0}
.rail-item{display:flex;align-items:center;justify-content:space-between;gap:6px;padding:5px 8px;border-bottom:1px solid rgba(37,42,53,.6);cursor:pointer;font-family:var(--mono);font-size:11px}
.rail-item:hover{background:var(--hover)}
.rail-item.active{background:var(--sel);border-left:2px solid var(--accent);padding-left:6px}
.rail-id{min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.rail-r{display:flex;align-items:center;gap:6px;flex-shrink:0}
.sq-row{display:inline-flex;gap:2px}
.sq{width:7px;height:7px;display:inline-block}
.sq.p{background:var(--ok)}.sq.f{background:var(--bad)}

.detail-pane{overflow:auto;min-height:0;min-width:0;background:var(--bg);padding:10px 12px;display:flex;flex-direction:column;gap:10px}
.matrix-work{overflow:auto;min-height:0;padding:10px 12px;display:flex;flex-direction:column;gap:10px}
.box{background:var(--panel);border:1px solid var(--line)}
.box-hdr{display:flex;align-items:center;justify-content:space-between;padding:5px 10px;background:var(--surface);border-bottom:1px solid var(--line);font-size:11.5px;font-weight:600;gap:8px;flex-wrap:wrap}
.box-sub{font-family:var(--mono);font-size:10.5px;color:var(--ink3);font-weight:400}
.box-body{padding:8px 10px;overflow-x:auto}
.tbl{width:100%;border-collapse:collapse;font-family:var(--mono);font-size:11px}
.tbl th{text-align:left;background:var(--surface);color:var(--ink3);font-weight:500;padding:4px 8px;border-bottom:1px solid var(--line);font-size:10px;text-transform:uppercase;letter-spacing:.04em}
.tbl td{padding:4px 8px;border-bottom:1px solid rgba(37,42,53,.55);vertical-align:top}
.tbl tr:hover td{background:var(--hover)}

.st-tag{font-family:var(--mono);font-size:10px;padding:1px 5px;border:1px solid;font-weight:600}
.st-ok{color:var(--ok);border-color:rgba(98,184,143,.4);background:rgba(98,184,143,.09)}
.st-bad{color:var(--bad);border-color:rgba(224,108,117,.45);background:rgba(224,108,117,.1)}
.st-warn{color:var(--warn);border-color:rgba(209,154,102,.45);background:rgba(209,154,102,.09)}
.st-info{color:var(--accent);border-color:rgba(76,139,245,.4);background:rgba(76,139,245,.08)}

.code{background:#0d0f13;border:1px solid var(--line);padding:8px 10px;font-family:var(--mono);font-size:11px;white-space:pre-wrap;word-break:break-word;max-height:240px;overflow:auto;color:var(--ink);margin:4px 0}
[data-theme="light"] .code{background:#f7f9fc}
.diff-add{color:var(--ok);background:rgba(98,184,143,.1);display:block;padding:0 4px}
.diff-del{color:var(--bad);background:rgba(224,108,117,.1);display:block;padding:0 4px}
.diff-eq{color:var(--ink2);display:block;padding:0 4px}
.wf-bar{display:flex;align-items:center;gap:8px;margin:3px 0;font-family:var(--mono);font-size:10.5px}
.wf-track{flex:1;height:10px;background:var(--bg);border:1px solid var(--line);position:relative}
.wf-fill{height:100%;background:var(--accent)}
.turn-box{border-left:2px solid var(--accent);padding:4px 0 6px 10px;margin:6px 0}
.grid-2{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.hm-cell{cursor:pointer;text-align:center;font-weight:600}
.hm-cell:hover{outline:1px solid var(--accent)}

.statusbar{display:flex;align-items:center;justify-content:space-between;background:#0d0f13;border-top:1px solid var(--line);padding:0 10px;font-family:var(--mono);font-size:10.5px;color:var(--ink3);user-select:none}
[data-theme="light"] .statusbar{background:#e9edf4}
@media(max-width:960px){.split-work{grid-template-columns:1fr}.grid-2{grid-template-columns:1fr}}
</style>
</head>
<body>
<div class="shell">
  <header class="topbar">
    <div class="brand-row">
      <span class="brand-title">evalspec</span>
      <span class="mode-tag">__MODE__</span>
      <span class="vsep"></span>
      <span class="subtitle" id="suite-subtitle"></span>
    </div>
    <div class="toolbar">
      <button type="button" class="tb-btn" id="btn-export-json">Export JSON</button>
      <button type="button" class="tb-btn" id="btn-theme">Light / Dark</button>
    </div>
  </header>
  <div class="meta-strip" id="meta-strip"></div>
  <main id="workspace" style="min-height:0;display:flex;flex-direction:column"></main>
  <footer class="statusbar">
    <span id="status-left">evalspec workbench report</span>
    <span id="status-right">offline HTML</span>
  </footer>
</div>
<script>
const MODE = "__MODE__";
const DATA = __PAYLOAD_JSON__;
const el = id => document.getElementById(id);
const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct = n => (Number(n || 0) * 100).toFixed(1) + "%";
const usd = n => "$" + Number(n || 0).toFixed(5);

el("btn-theme").onclick = () => {
  const cur = document.documentElement.getAttribute("data-theme");
  document.documentElement.setAttribute("data-theme", cur === "dark" ? "light" : "dark");
};
el("btn-export-json").onclick = () => {
  const a = document.createElement("a");
  const blob = new Blob([JSON.stringify(DATA, null, 2)], { type: "application/json" });
  a.href = URL.createObjectURL(blob);
  a.download = "evalspec-" + MODE + ".json";
  a.click();
  URL.revokeObjectURL(a.href);
};

const ui = { filter: "all", tag: "all", query: "", selectedId: null, matrixCell: null };

function metaCell(k, v, cls, sub) {
  return '<div class="meta-cell"><span class="meta-k">' + esc(k) + '</span><span class="meta-v ' + (cls || "") + '">' + esc(v) + '</span>' + (sub ? '<span class="meta-sub">' + esc(sub) + '</span>' : '') + '</div>';
}

function lineDiffHtml(aStr, bStr) {
  const a = String(aStr || "").split("\n");
  const b = String(bStr || "").split("\n");
  const n = a.length, m = b.length;
  const dp = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) {
      dp[i][j] = a[i] === b[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  const lines = [];
  let i = 0, j = 0;
  while (i < n && j < m) {
    if (a[i] === b[j]) { lines.push('<span class="diff-eq">  ' + esc(a[i]) + '</span>'); i++; j++; }
    else if (dp[i + 1][j] >= dp[i][j + 1]) { lines.push('<span class="diff-del">- ' + esc(a[i]) + '</span>'); i++; }
    else { lines.push('<span class="diff-add">+ ' + esc(b[j]) + '</span>'); j++; }
  }
  while (i < n) { lines.push('<span class="diff-del">- ' + esc(a[i]) + '</span>'); i++; }
  while (j < m) { lines.push('<span class="diff-add">+ ' + esc(b[j]) + '</span>'); j++; }
  return '<div class="code">' + (lines.join("") || '<span class="diff-eq">(empty)</span>') + '</div>';
}

function renderTrialDetail(tr) {
  const trace = Array.isArray(tr.trace) ? tr.trace : [];
  const totalLat = Math.max(1, tr.latency_ms || 1);
  let traceHtml = "";
  if (trace.length > 1) {
    traceHtml = '<div style="margin:6px 0">' + trace.map(st => {
      const w = Math.max(4, Math.min(100, (Number(st.latency_ms || 0) / totalLat) * 100));
      const tcalls = (st.tool_calls || []).map(tc => '<span class="st-tag st-info">' + esc(tc.name) + '(' + esc(JSON.stringify(tc.arguments || {})) + ')</span>').join(" ");
      const tres = (st.tool_results || []).map(r => '<div class="code">tool:' + esc(r.name) + ' -> ' + esc(r.output) + '</div>').join("");
      return '<div class="turn-box">'
        + '<div class="wf-bar"><span style="color:var(--accent)">Turn ' + st.turn + '</span>'
        + '<div class="wf-track"><div class="wf-fill" style="width:' + w.toFixed(1) + '%"></div></div>'
        + '<span>' + Number(st.latency_ms || 0).toFixed(1) + 'ms · ' + ((st.prompt_tokens || 0) + (st.completion_tokens || 0) + (st.reasoning_tokens || 0)) + ' tok</span></div>'
        + (tcalls ? '<div style="margin:4px 0;display:flex;gap:4px;flex-wrap:wrap">' + tcalls + '</div>' : '')
        + tres
        + (st.content ? '<div class="code">' + esc(st.content) + '</div>' : '')
        + '</div>';
    }).join("") + '</div>';
  } else {
    const tcalls = (tr.tool_calls || []).map(tc => '<span class="st-tag st-info">' + esc(tc.name) + '(' + esc(JSON.stringify(tc.arguments || {})) + ')</span>').join(" ");
    traceHtml = (tcalls ? '<div style="margin:4px 0;display:flex;gap:4px;flex-wrap:wrap">' + tcalls + '</div>' : '')
      + '<div class="code">' + esc(tr.output || tr.output_preview || "(empty)") + '</div>';
  }
  const aRows = (tr.assertions || []).map(a =>
    '<tr><td>' + esc(a.grader) + '</td><td><span class="st-tag ' + (a.passed ? 'st-ok' : 'st-bad') + '">' + (a.passed ? 'PASS' : 'FAIL') + (a.score !== undefined ? ' ' + a.score : '') + '</span></td><td style="color:var(--ink2)">' + esc(a.detail) + '</td></tr>'
  ).join("");
  return '<div class="box" style="margin-bottom:8px"><div class="box-hdr">'
    + '<span><span class="st-tag ' + (tr.passed ? 'st-ok' : 'st-bad') + '">TRIAL #' + tr.trial + ' ' + (tr.passed ? 'PASS' : 'FAIL') + '</span> '
    + (tr.turns > 1 ? '<span class="st-tag st-info">' + tr.turns + ' turns</span> ' : '')
    + (tr.cached ? '<span class="st-tag st-info">cached</span> ' : '')
    + (tr.error ? '<span class="st-tag st-bad">error</span>' : '')
    + '</span>'
    + '<span class="box-sub">' + Number(tr.latency_ms || 0).toFixed(1) + 'ms · ' + tr.total_tokens + ' tok'
    + (tr.reasoning_tokens ? ' (' + tr.reasoning_tokens + ' reason)' : '')
    + ' · ' + usd(tr.cost_usd) + '</span></div>'
    + '<div class="box-body">' + traceHtml
    + '<table class="tbl"><thead><tr><th>Grader</th><th>Result</th><th>Detail</th></tr></thead><tbody>' + aRows + '</tbody></table>'
    + '</div></div>';
}

function renderRunChartSvg(cases) {
  if (!cases.length) return "";
  const maxLat = Math.max(...cases.map(c => Number(c.avg_latency_ms || 0)), 1);
  const W = 820, rowH = 21, padL = 200, padR = 110, H = cases.length * rowH + 10;
  const pw = W - padL - padR;
  const rows = cases.map((c, i) => {
    const y = 5 + i * rowH;
    const w = Math.max(3, (Number(c.avg_latency_ms || 0) / maxLat) * pw);
    const col = c.passed ? "#62b88f" : c.pass_at_k ? "#d19a66" : "#e06c75";
    const lbl = c.id.length > 26 ? c.id.slice(0, 25) + "~" : c.id;
    return '<g data-pick="' + esc(c.id) + '" style="cursor:pointer">'
      + '<text x="4" y="' + (y + 13) + '" fill="var(--ink2)" font-family="var(--mono)" font-size="10.5">' + esc(lbl) + '</text>'
      + '<rect x="' + padL + '" y="' + (y + 4) + '" width="' + w.toFixed(1) + '" height="11" fill="' + col + '" fill-opacity="0.82"/>'
      + '<text x="' + (padL + w + 6).toFixed(1) + '" y="' + (y + 13) + '" fill="var(--ink3)" font-family="var(--mono)" font-size="10">' + Number(c.avg_latency_ms || 0).toFixed(1) + 'ms · ' + pct(c.pass_rate) + '</text></g>';
  }).join("");
  return '<svg width="100%" viewBox="0 0 ' + W + ' ' + H + '">' + rows + '</svg>';
}

function mountRun() {
  const r = DATA;
  el("suite-subtitle").textContent = r.suite + " · " + r.provider + "/" + r.model;
  const prCls = r.pass_rate >= 0.9 ? "ok" : r.pass_rate >= 0.6 ? "warn" : "bad";
  el("meta-strip").innerHTML =
    metaCell("PASS^" + r.trials_per_case, pct(r.pass_rate), prCls, r.passed_cases + "/" + r.total_cases)
    + metaCell("MEAN TRIAL", pct(r.mean_trial_pass_rate ?? r.pass_rate), "", "pass@k " + pct(r.pass_at_k_rate))
    + metaCell("P50 / P95", Number(r.p50_latency_ms || 0).toFixed(1) + "ms", "", "p95 " + Number(r.p95_latency_ms || 0).toFixed(1) + "ms")
    + metaCell("TOKENS", String(r.total_tokens), "", (r.prompt_tokens || 0) + " in / " + (r.completion_tokens || 0) + " out")
    + metaCell("COST", usd(r.total_cost_usd), "", r.judge_cost_usd ? "judge " + usd(r.judge_cost_usd) : "USD")
    + metaCell("ERRORS", String(r.error_trials || 0), r.error_trials ? "bad" : "ok", (r.cached_trials || 0) + " cached");

  const allTags = ["all", ...new Set((r.cases || []).flatMap(c => c.tags || []))];
  if (!ui.selectedId && r.cases && r.cases.length) ui.selectedId = r.cases[0].id;

  el("workspace").innerHTML =
    '<div class="split-work" style="flex:1">'
    + '<aside class="rail">'
    + '<div class="rail-ctrl">'
    + '<input class="inp" id="q-inp" placeholder="Filter case id..." value="' + esc(ui.query) + '"/>'
    + '<div class="btn-row" id="f-bar">' + ["all", "pass", "fail", "flaky"].map(f => '<button type="button" class="f-btn' + (ui.filter === f ? ' active' : '') + '" data-f="' + f + '">' + f + '</button>').join("") + '</div>'
    + (allTags.length > 1 ? '<div class="btn-row" id="t-bar">' + allTags.map(t => '<button type="button" class="f-btn' + (ui.tag === t ? ' active' : '') + '" data-t="' + esc(t) + '">' + (t === "all" ? "all tags" : "#" + esc(t)) + '</button>').join("") + '</div>' : '')
    + '</div>'
    + '<div class="rail-list" id="results-body"></div>'
    + '</aside>'
    + '<section class="detail-pane" id="detail-pane"></section>'
    + '</div>';

  el("q-inp").oninput = e => { ui.query = e.target.value; updateRunList(); };
  el("f-bar").querySelectorAll("button").forEach(b => b.onclick = () => {
    ui.filter = b.dataset.f;
    el("f-bar").querySelectorAll("button").forEach(x => x.classList.toggle("active", x.dataset.f === ui.filter));
    updateRunList();
  });
  const tb = el("t-bar");
  if (tb) tb.querySelectorAll("button").forEach(b => b.onclick = () => {
    ui.tag = b.dataset.t;
    tb.querySelectorAll("button").forEach(x => x.classList.toggle("active", x.dataset.t === ui.tag));
    updateRunList();
  });
  el("status-left").textContent = r.suite + " · " + r.total_cases + " cases · " + r.trials_per_case + " trial(s)/case";
  updateRunList();
}

function updateRunList() {
  const r = DATA;
  const filtered = (r.cases || []).filter(c => {
    if (ui.filter === "pass" && !c.passed) return false;
    if (ui.filter === "fail" && c.passed) return false;
    if (ui.filter === "flaky" && !(c.pass_at_k && !c.passed)) return false;
    if (ui.tag !== "all" && !(c.tags || []).includes(ui.tag)) return false;
    if (ui.query && !c.id.toLowerCase().includes(ui.query.toLowerCase())) return false;
    return true;
  });
  if (filtered.length && !filtered.some(c => c.id === ui.selectedId)) ui.selectedId = filtered[0].id;
  const body = el("results-body");
  body.innerHTML = filtered.map(c => {
    const sqs = (c.trials || []).map(tr => '<span class="sq ' + (tr.passed ? 'p' : 'f') + '" title="Trial #' + tr.trial + '"></span>').join("");
    return '<div class="rail-item' + (c.id === ui.selectedId ? ' active' : '') + '" data-cid="' + esc(c.id) + '">'
      + '<span class="rail-id">' + esc(c.id) + '</span>'
      + '<span class="rail-r"><span class="sq-row">' + sqs + '</span><span style="color:var(--ink3)">' + Number(c.avg_latency_ms || 0).toFixed(0) + 'ms</span></span>'
      + '</div>';
  }).join("") || '<div style="padding:10px;color:var(--ink3)">No matching cases</div>';
  body.querySelectorAll(".rail-item").forEach(row => row.onclick = () => {
    ui.selectedId = row.dataset.cid;
    updateRunList();
  });

  const sel = (r.cases || []).find(c => c.id === ui.selectedId);
  const dp = el("detail-pane");
  const chartBox = '<div class="box"><div class="box-hdr"><span>Case Latency &amp; Reliability Profile</span><span class="box-sub">Click bar to inspect case</span></div><div class="box-body">' + renderRunChartSvg(r.cases || []) + '</div></div>';
  if (!sel) {
    dp.innerHTML = chartBox;
    return;
  }
  const stCls = sel.passed ? "st-ok" : sel.pass_at_k ? "st-warn" : "st-bad";
  const stTxt = sel.passed ? "PASS" : sel.pass_at_k ? "FLAKY" : "FAIL";
  dp.innerHTML = chartBox
    + '<div class="box"><div class="box-hdr"><span>' + esc(sel.id) + ' <span class="st-tag ' + stCls + '">' + stTxt + ' ' + pct(sel.pass_rate) + '</span> '
    + (sel.tags || []).map(t => '<span class="st-tag st-info">#' + esc(t) + '</span>').join(" ") + '</span>'
    + '<span class="box-sub">avg ' + Number(sel.avg_latency_ms || 0).toFixed(1) + 'ms · ' + sel.total_tokens + ' tok · ' + usd(sel.total_cost_usd) + '</span></div>'
    + '<div class="box-body">' + (sel.trials || []).map(renderTrialDetail).join("") + '</div></div>';
  dp.querySelectorAll("[data-pick]").forEach(g => g.onclick = () => {
    ui.selectedId = g.dataset.pick;
    updateRunList();
  });
}

function mountDiff() {
  const { diff } = DATA;
  el("suite-subtitle").textContent = diff.suite + " · " + diff.baseline_model + " -> " + diff.candidate_model;
  const ciTxt = "[" + (Number(diff.bootstrap_ci_low || 0) * 100).toFixed(1) + "%, " + (Number(diff.bootstrap_ci_high || 0) * 100).toFixed(1) + "%]";
  el("meta-strip").innerHTML =
    metaCell("PASS DELTA", (diff.pass_rate_delta >= 0 ? "+" : "") + pct(diff.pass_rate_delta), diff.pass_rate_delta < 0 ? "bad" : diff.pass_rate_delta > 0 ? "ok" : "", pct(diff.baseline_pass_rate) + " -> " + pct(diff.candidate_pass_rate))
    + metaCell("REGRESSIONS", String(diff.regressions.length), diff.regressions.length ? "bad" : "ok", (diff.partial_regressions || []).length + " partial")
    + metaCell("IMPROVEMENTS", String(diff.improvements.length), "ok", (diff.partial_improvements || []).length + " partial")
    + metaCell("BOOT 95% CI", ciTxt, "", "p=" + Number(diff.bootstrap_p_value ?? 1).toFixed(4) + " / mc=" + Number(diff.mcnemar_p_value ?? 1).toFixed(4))
    + metaCell("LATENCY Δ", (diff.p50_latency_delta_ms >= 0 ? "+" : "") + Number(diff.p50_latency_delta_ms || 0).toFixed(1) + "ms", "", "p95 " + (Number(diff.p95_latency_delta_ms || 0) >= 0 ? "+" : "") + Number(diff.p95_latency_delta_ms || 0).toFixed(1) + "ms")
    + metaCell("TOKENS / COST", (diff.total_tokens_delta >= 0 ? "+" : "") + diff.total_tokens_delta, "", (diff.total_cost_delta_usd >= 0 ? "+" : "") + usd(diff.total_cost_delta_usd));

  if (!ui.selectedId && diff.case_deltas && diff.case_deltas.length) ui.selectedId = diff.case_deltas[0].id;
  el("workspace").innerHTML =
    '<div class="split-work" style="flex:1">'
    + '<aside class="rail">'
    + '<div class="rail-ctrl">'
    + '<input class="inp" id="q-inp" placeholder="Filter case id..." value="' + esc(ui.query) + '"/>'
    + '<div class="btn-row" id="f-bar">' + ["all", "regressions", "improvements", "changed"].map(f => '<button type="button" class="f-btn' + (ui.filter === f ? ' active' : '') + '" data-f="' + f + '">' + f + '</button>').join("") + '</div>'
    + '</div>'
    + '<div class="rail-list" id="results-body"></div>'
    + '</aside>'
    + '<section class="detail-pane" id="detail-pane"></section>'
    + '</div>';

  el("q-inp").oninput = e => { ui.query = e.target.value; updateDiffList(); };
  el("f-bar").querySelectorAll("button").forEach(b => b.onclick = () => {
    ui.filter = b.dataset.f;
    el("f-bar").querySelectorAll("button").forEach(x => x.classList.toggle("active", x.dataset.f === ui.filter));
    updateDiffList();
  });
  updateDiffList();
}

function updateDiffList() {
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
  if (deltas.length && !deltas.some(d => d.id === ui.selectedId)) ui.selectedId = deltas[0].id;
  const tagOf = st => {
    if (st === "regression") return '<span class="st-tag st-bad">REG</span>';
    if (st === "partial_regression") return '<span class="st-tag st-warn">P-REG</span>';
    if (st === "improvement" || st === "partial_improvement") return '<span class="st-tag st-ok">IMP</span>';
    if (st === "added") return '<span class="st-tag st-info">ADD</span>';
    if (st === "removed") return '<span class="st-tag st-warn">REM</span>';
    return '<span class="box-sub">eq</span>';
  };
  const body = el("results-body");
  body.innerHTML = deltas.map(d =>
    '<div class="rail-item' + (d.id === ui.selectedId ? ' active' : '') + '" data-cid="' + esc(d.id) + '">'
    + '<span class="rail-id">' + esc(d.id) + '</span>'
    + '<span class="rail-r">' + tagOf(d.status) + '</span>'
    + '</div>'
  ).join("") || '<div style="padding:10px;color:var(--ink3)">No matching cases</div>';
  body.querySelectorAll(".rail-item").forEach(row => row.onclick = () => {
    ui.selectedId = row.dataset.cid;
    updateDiffList();
  });

  const sel = (diff.case_deltas || []).find(d => d.id === ui.selectedId);
  const dp = el("detail-pane");
  const grKeys = Object.keys(diff.grader_regressions || {});
  const attrBox = grKeys.length
    ? '<div class="box"><div class="box-hdr"><span>Per-Grader Regression Attribution</span></div><div class="box-body" style="display:flex;gap:6px;flex-wrap:wrap">'
      + grKeys.map(g => '<span class="st-tag st-bad">' + esc(g) + ': ' + diff.grader_regressions[g] + '</span>').join("")
      + '</div></div>'
    : "";
  if (!sel) {
    dp.innerHTML = attrBox + '<div class="box"><div class="box-body">Select a case to compare baseline vs candidate outputs.</div></div>';
    return;
  }
  const bc = bMap[sel.id], cc = cMap[sel.id];
  const bOut = bc && bc.trials && bc.trials[0] ? (bc.trials[0].output || bc.trials[0].output_preview || "") : "";
  const cOut = cc && cc.trials && cc.trials[0] ? (cc.trials[0].output || cc.trials[0].output_preview || "") : "";
  const bTools = bc && bc.trials && bc.trials[0] ? (bc.trials[0].tool_calls || []).map(t => t.name + "(" + JSON.stringify(t.arguments || {}) + ")").join("\n") : "";
  const cTools = cc && cc.trials && cc.trials[0] ? (cc.trials[0].tool_calls || []).map(t => t.name + "(" + JSON.stringify(t.arguments || {}) + ")").join("\n") : "";
  dp.innerHTML = attrBox
    + '<div class="box"><div class="box-hdr"><span>' + esc(sel.id) + ' · ' + esc(sel.status.toUpperCase()) + '</span>'
    + '<span class="box-sub">rate ' + (sel.baseline_pass_rate === null ? '-' : pct(sel.baseline_pass_rate)) + ' -> ' + (sel.candidate_pass_rate === null ? '-' : pct(sel.candidate_pass_rate))
    + ' · lat ' + (sel.latency_delta_ms >= 0 ? '+' : '') + Number(sel.latency_delta_ms || 0).toFixed(1) + 'ms · tok ' + (sel.tokens_delta >= 0 ? '+' : '') + sel.tokens_delta + '</span></div>'
    + '<div class="box-body">'
    + '<div class="box-sub" style="margin-bottom:4px">Inline Output Diff (Trial #1)</div>' + lineDiffHtml(bOut, cOut)
    + ((bTools || cTools) ? '<div class="box-sub" style="margin:8px 0 4px">Tool Call Trajectory Diff</div>' + lineDiffHtml(bTools, cTools) : '')
    + '</div></div>'
    + '<div class="grid-2">'
    + '<div class="box"><div class="box-hdr"><span>Baseline (' + esc(diff.baseline_model) + ')</span></div><div class="box-body">' + (bc ? (bc.trials || []).map(renderTrialDetail).join("") : '(absent)') + '</div></div>'
    + '<div class="box"><div class="box-hdr"><span>Candidate (' + esc(diff.candidate_model) + ')</span></div><div class="box-body">' + (cc ? (cc.trials || []).map(renderTrialDetail).join("") : '(absent)') + '</div></div>'
    + '</div>';
}

function mountMatrix() {
  const m = DATA;
  const entries = m.entries || [];
  el("suite-subtitle").textContent = m.suite + " · " + entries.length + " target(s)";
  const best = entries.slice().sort((a, b) => (b.result.pass_rate - a.result.pass_rate) || (a.result.total_cost_usd - b.result.total_cost_usd))[0];
  el("meta-strip").innerHTML =
    metaCell("TARGETS", String(entries.length), "", "trials=" + m.trials_per_case)
    + (best ? metaCell("TOP TARGET", best.label, "ok", pct(best.result.pass_rate) + " · " + usd(best.result.total_cost_usd)) : "");

  const maxCost = Math.max(...entries.map(e => Number(e.result.total_cost_usd || 0)), 0.00001);
  const W = 880, H = 220, padL = 56, padR = 190, padT = 18, padB = 30;
  const pw = W - padL - padR, ph = H - padT - padB;
  const placed = [];
  const palette = ["#62b88f", "#4c8bf5", "#b48ead", "#d19a66", "#e06c75"];
  const dots = entries.map((e, idx) => {
    const r = e.result;
    const x = padL + (Number(r.total_cost_usd || 0) / maxCost) * pw;
    const y = padT + (1 - Number(r.pass_rate || 0)) * ph;
    let ly = y + 4;
    while (placed.some(py => Math.abs(py - ly) < 14)) ly += 14;
    placed.push(ly);
    const col = palette[idx % palette.length];
    return '<line x1="' + x.toFixed(1) + '" y1="' + y.toFixed(1) + '" x2="' + (x + 10).toFixed(1) + '" y2="' + (ly - 3).toFixed(1) + '" stroke="' + col + '" stroke-opacity="0.5"/>'
      + '<circle cx="' + x.toFixed(1) + '" cy="' + y.toFixed(1) + '" r="4.5" fill="' + col + '"/>'
      + '<text x="' + (x + 12).toFixed(1) + '" y="' + ly.toFixed(1) + '" fill="var(--ink)" font-family="var(--mono)" font-size="10.5">' + esc(e.label) + ' (' + pct(r.pass_rate) + ')</text>';
  }).join("");

  const caseIds = [...new Set(entries.flatMap(e => (e.result.cases || []).map(c => c.id)))];
  el("workspace").innerHTML =
    '<div class="matrix-work">'
    + '<div class="box"><div class="box-hdr"><span>Cost vs. Pass^' + m.trials_per_case + ' Pareto Plot</span><span class="box-sub">Top-left = highest pass rate at lowest cost</span></div>'
    + '<div class="box-body"><svg width="100%" viewBox="0 0 ' + W + ' ' + H + '">'
    + '<rect x="' + padL + '" y="' + padT + '" width="' + pw + '" height="' + ph + '" fill="#0d0f13" stroke="#252a35"/>'
    + '<text x="8" y="' + (padT + 8) + '" fill="#636d80" font-family="var(--mono)" font-size="10">100%</text>'
    + '<text x="16" y="' + (H - padB) + '" fill="#636d80" font-family="var(--mono)" font-size="10">0%</text>'
    + '<text x="' + (padL + pw - 60) + '" y="' + (H - 8) + '" fill="#636d80" font-family="var(--mono)" font-size="10">Cost (USD)</text>'
    + dots + '</svg></div></div>'
    + '<div class="box"><div class="box-hdr"><span>Target Leaderboard</span></div><div class="box-body" style="padding:0"><table class="tbl"><thead><tr><th>Target</th><th>Pass^' + m.trials_per_case + '</th><th>Mean Trial</th><th>p50</th><th>p95</th><th>Tokens</th><th>Cost</th></tr></thead><tbody>'
    + entries.map(e => {
      const r = e.result;
      return '<tr><td><b>' + esc(e.label) + '</b></td><td>' + pct(r.pass_rate) + ' (' + r.passed_cases + '/' + r.total_cases + ')</td><td>' + pct(r.mean_trial_pass_rate) + '</td><td>' + Number(r.p50_latency_ms || 0).toFixed(1) + 'ms</td><td>' + Number(r.p95_latency_ms || 0).toFixed(1) + 'ms</td><td>' + r.total_tokens + '</td><td>' + usd(r.total_cost_usd) + '</td></tr>';
    }).join("")
    + '</tbody></table></div></div>'
    + '<div class="box"><div class="box-hdr"><span>Per-Case Heatmap</span><span class="box-sub">Click any cell to inspect trial trace</span></div><div class="box-body" style="padding:0"><table class="tbl"><thead><tr><th>Case</th>'
    + entries.map(e => '<th>' + esc(e.label) + '</th>').join("") + '</tr></thead><tbody>'
    + caseIds.map(cid => '<tr><td>' + esc(cid) + '</td>' + entries.map((e, eIdx) => {
      const c = (e.result.cases || []).find(x => x.id === cid);
      if (!c) return '<td style="color:var(--ink3)">-</td>';
      const bg = c.passed ? "rgba(98,184,143,.18)" : c.pass_at_k ? "rgba(209,154,102,.18)" : "rgba(224,108,117,.18)";
      const col = c.passed ? "var(--ok)" : c.pass_at_k ? "var(--warn)" : "var(--bad)";
      return '<td class="hm-cell" data-eidx="' + eIdx + '" data-cid="' + esc(cid) + '" style="background:' + bg + ';color:' + col + '">' + pct(c.pass_rate) + '</td>';
    }).join("") + '</tr>').join("")
    + '</tbody></table></div></div>'
    + '<div id="matrix-detail"></div>'
    + '</div>';

  el("workspace").querySelectorAll(".hm-cell").forEach(cell => cell.onclick = () => {
    const e = entries[Number(cell.dataset.eidx)];
    const c = (e.result.cases || []).find(x => x.id === cell.dataset.cid);
    if (!c) return;
    el("matrix-detail").innerHTML = '<div class="box"><div class="box-hdr"><span>' + esc(e.label) + ' / ' + esc(c.id) + '</span><span class="box-sub">' + pct(c.pass_rate) + '</span></div><div class="box-body">' + (c.trials || []).map(renderTrialDetail).join("") + '</div></div>';
    el("matrix-detail").scrollIntoView({ behavior: "smooth", block: "nearest" });
  });
}

if (MODE === "diff") mountDiff();
else if (MODE === "matrix") mountMatrix();
else mountRun();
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
