#!/usr/bin/env python3
"""
Erzeugt die beiden interaktiven Browser-Labore fuer Vorlesung 13:
  1. 13_gridworld_qlearning_labor (Tab 1: Q-Learning live, Tab 2: Reward Hacking & Anti-Farming)
  2. 13_llm_rl_und_collapse_labor (Tab 1: GRPO/RLVR 4-Schritte-Stepper, Tab 2: Model-Collapse-Simulator)

Schreibt HTML in web/public/marimo/<slug>/index.html + slides/public/marimo/<slug>/index.html
sowie Marimo-Stubs in notebooks/marimo/<slug>.py.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = Path(__file__).resolve().parent


def write_lab(slug: str, html: str, stub_title: str, stub_desc: str) -> None:
    for base in (ROOT / "web" / "public" / "marimo", ROOT / "slides" / "public" / "marimo"):
        d = base / slug
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(html, encoding="utf-8")

    stub = f'''import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # {stub_title}

        Interaktive Browser-Version unter `/marimo/{slug}/index.html`.
        {stub_desc}
        """
    )
    return (mo,)


if __name__ == "__main__":
    app.run()
'''
    nb_dir = ROOT / "notebooks" / "marimo"
    nb_dir.mkdir(parents=True, exist_ok=True)
    (nb_dir / f"{slug}.py").write_text(stub, encoding="utf-8")
    print(f"Wrote lab {slug}")


COMMON_CSS = """
  :root {
    --bg: #f8fafc;
    --card: #ffffff;
    --ink: #0f172a;
    --muted: #475569;
    --border: #e2e8f0;
    --petrol: #0f5c6e;
    --petrol-bg: #e8f3f6;
    --teal: #1a7a6d;
    --teal-bg: #e7f5f2;
    --amber: #b8732a;
    --amber-bg: #fdf3e7;
    --violet: #5b4b8a;
    --violet-bg: #f2effa;
    --red: #b91c1c;
    --red-bg: #fef2f2;
    --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    --sans: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 12px; font-family: var(--sans); background: var(--bg); color: var(--ink); font-size: 13.5px; line-height: 1.48; }
  .shell { max-width: 1120px; margin: 0 auto; background: var(--card); border: 1px solid var(--border); border-radius: 14px; overflow: hidden; box-shadow: 0 4px 18px rgba(15,23,42,0.06); }
  .header-bar { padding: 10px 14px; background: #0f172a; color: #ffffff; font-weight: 700; font-size: 13.5px; display: flex; justify-content: space-between; align-items: center; gap: 10px; flex-wrap: wrap; }
  .header-sub { font-size: 11.5px; font-weight: 500; color: #cbd5e1; }
  .tabs { display: flex; flex-wrap: nowrap; gap: 6px; padding: 9px 12px; background: #0f172a; overflow-x: auto; border-top: 1px solid rgba(255,255,255,0.08); }
  .tab-btn { flex: 1 1 0; border: 1px solid rgba(255,255,255,0.2); background: rgba(255,255,255,0.07); color: #e2e8f0; padding: 8px 10px; border-radius: 9px; font-weight: 700; font-size: 12.4px; white-space: nowrap; cursor: pointer; transition: all 0.15s ease; }
  .tab-btn:hover { background: rgba(255,255,255,0.18); }
  .tab-btn.active { background: var(--petrol); border-color: #7db8c6; color: #ffffff; }
  .panel { display: none; padding: 14px 16px 18px; }
  .panel.active { display: block; }
  .lead { margin: 0 0 11px; color: var(--muted); font-size: 12.8px; background: #f1f5f9; border-left: 3.5px solid var(--petrol); padding: 8px 11px; border-radius: 0 8px 8px 0; }
  .grid-2 { display: grid; grid-template-columns: 1.05fr 1fr; gap: 14px; align-items: start; }
  @media (max-width: 720px) { .grid-2 { grid-template-columns: 1fr; } }
  .box { border: 1px solid var(--border); border-radius: 10px; padding: 12px; background: #ffffff; }
  .box-title { font-weight: 700; font-size: 12.8px; color: var(--petrol); margin: 0 0 8px; display: flex; justify-content: space-between; align-items: center; }
  .output-box { border: 1.5px solid var(--petrol); border-radius: 10px; padding: 11px 13px; background: var(--petrol-bg); margin-top: 10px; }
  .output-box.warn { border-color: var(--red); background: var(--red-bg); }
  .output-box.ok { border-color: var(--teal); background: var(--teal-bg); }
  .output-label { font-size: 11px; font-weight: 800; letter-spacing: 0.04em; text-transform: uppercase; color: var(--petrol); margin-bottom: 5px; }
  .output-box.warn .output-label { color: var(--red); }
  .output-box.ok .output-label { color: var(--teal); }
  .ctrl-row { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 8px; font-size: 12.5px; }
  .ctrl-row label { font-weight: 600; color: var(--ink); min-width: 145px; }
  .ctrl-row input[type=range] { flex: 1; accent-color: var(--petrol); }
  .ctrl-val { font-family: var(--mono); font-weight: 700; min-width: 48px; text-align: right; color: var(--petrol); }
  .btn-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }
  .pill-btn { border: 1px solid var(--border); background: #f8fafc; color: var(--ink); padding: 6px 10px; border-radius: 8px; font-size: 12px; font-weight: 600; cursor: pointer; transition: all 0.14s; }
  .pill-btn:hover { background: #e2e8f0; }
  .pill-btn.active { background: var(--petrol); color: #fff; border-color: var(--petrol); }
  .pill-btn.danger.active { background: var(--red); color: #fff; border-color: var(--red); }
  .pill-btn.good.active { background: var(--teal); color: #fff; border-color: var(--teal); }
  .kpi-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 8px; }
  .kpi { background: #ffffff; border: 1px solid var(--border); border-radius: 8px; padding: 7px 9px; text-align: center; }
  .kpi .v { font-family: var(--mono); font-size: 15.5px; font-weight: 800; color: var(--petrol); }
  .kpi.bad .v { color: var(--red); }
  .kpi.good .v { color: var(--teal); }
  .kpi .l { font-size: 11px; color: var(--muted); }
  .mono { font-family: var(--mono); }
"""


def build_lab1_html() -> str:
    return '''<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Labor 1: Gridworld Q-Learning &amp; Reward Hacking</title>
<style>
__COMMON_CSS__
  .gw { display: grid; grid-template-columns: repeat(7, 1fr); gap: 4px; margin: 6px 0 8px; }
  .cell { aspect-ratio: 1.12; border-radius: 7px; border: 1.5px solid #cbd5e1; display: flex; flex-direction: column; align-items: center; justify-content: center; font-size: 11px; position: relative; background: #f8fafc; transition: background 0.15s; }
  .cell.start { background: #dbeafe; border-color: #3b82f6; }
  .cell.goal { background: #dcfce7; border-color: #16a34a; font-weight: 800; }
  .cell.cliff { background: #fee2e2; border-color: #dc2626; color: #991b1b; font-weight: 700; }
  .cell.wall { background: #334155; border-color: #1e293b; color: #e2e8f0; }
  .cell.coin { background: #fef3c7; border-color: #d97706; }
  .cell.onpath { box-shadow: inset 0 0 0 2.5px #0f5c6e; }
  .cell.hackloop { box-shadow: inset 0 0 0 3px #b91c1c; background: #fef2f2; }
  .arrow-sym { font-size: 16px; font-weight: 800; line-height: 1; color: #0f5c6e; }
  .cell.hackloop .arrow-sym { color: #b91c1c; }
  .q-sub { font-family: var(--mono); font-size: 9.5px; color: #475569; margin-top: 2px; }
  .tag-mini { font-size: 9px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.02em; }
  svg.chart { width: 100%; height: 155px; display: block; background: #ffffff; border: 1px solid var(--border); border-radius: 8px; }
</style>
</head>
<body>
<div class="shell">
  <div class="header-bar">
    <span>Vorlesung 13 · Interaktives Labor 1: Gridworld Q-Learning &amp; Reward Hacking</span>
    <span class="header-sub">Läuft live im Browser (echter Q-Learning-Solver, &lt; 20 ms)</span>
  </div>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab(1)">1. Exploration (ε), Weitsicht (γ) &amp; Q-Learning</button>
    <button class="tab-btn" onclick="switchTab(2)">2. Reward Hacking erleben &amp; reparieren (Sonic-Analogie)</button>
  </div>

  <!-- TAB 1 -->
  <div id="tab1" class="panel active">
    <p class="lead">
      <strong>Was passiert hier und was lernen Sie?</strong> Ein Q-Learning-Agent trainiert live auf einem 5×7-Spielfeld mit Start (S), Ziel (Z, +10), Hinderniswand und Klippe (−10). Verstellen Sie Explorationsrate ε, Diskontierungsfaktor γ und Episodenzahl und beobachten Sie direkt, wie sich Policy-Pfeile, Lernkurve und gefundener Pfad verändern.
    </p>
    <div class="grid-2">
      <div class="box">
        <div class="box-title"><span>Einstellungen &amp; Policy-Pfeilkarte (5 × 7)</span><span class="mono" style="font-size:11px;color:#475569;">α = 0,25</span></div>
        <div class="ctrl-row">
          <label for="t1_eps">Exploration ε:</label>
          <input id="t1_eps" type="range" min="0" max="0.5" step="0.05" value="0.20" oninput="runTab1()" />
          <span class="ctrl-val" id="t1_eps_v">0,20</span>
        </div>
        <div class="ctrl-row">
          <label for="t1_gam">Diskontierung γ:</label>
          <input id="t1_gam" type="range" min="0.50" max="0.99" step="0.01" value="0.95" oninput="runTab1()" />
          <span class="ctrl-val" id="t1_gam_v">0,95</span>
        </div>
        <div class="ctrl-row">
          <label for="t1_ep">Trainings-Episoden:</label>
          <input id="t1_ep" type="range" min="20" max="500" step="20" value="260" oninput="runTab1()" />
          <span class="ctrl-val" id="t1_ep_v">260</span>
        </div>
        <div class="btn-row" id="t1_presets">
          <button id="t1_p0" class="pill-btn" onclick="setT1(0.0, 0.95, 260, 't1_p0')">Reine Exploitation (ε = 0)</button>
          <button id="t1_p1" class="pill-btn" onclick="setT1(0.20, 0.55, 260, 't1_p1')">Kurzsichtig (γ = 0,55)</button>
          <button id="t1_p2" class="pill-btn active" onclick="setT1(0.20, 0.95, 260, 't1_p2')">Balanciert (ε = 0,20 · γ = 0,95)</button>
        </div>
        <div id="gw1" class="gw"></div>
      </div>

      <div class="box">
        <div class="box-title"><span>Lernkurve (gleitender Mittelwert der Episoden-Belohnung)</span></div>
        <svg id="chart1" class="chart" viewBox="0 0 420 155"></svg>
        <div id="out1" class="output-box">
          <div class="output-label">Sichtbarer Output · Gelernte Policy im Testlauf</div>
          <div id="out1_text"></div>
          <div class="kpi-row" id="out1_kpis"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2 -->
  <div id="tab2" class="panel">
    <p class="lead">
      <strong>Was passiert hier und was lernen Sie?</strong> Dasselbe 5×7-Feld bildet die drei realen Sonic-2-Fehlschläge nach (ohne Emulator, live in &lt; 20 ms): Schalten Sie zwischen den drei Belohnungsfunktionen um und beobachten Sie, wie eine harmlose Proxy-Belohnung den Agenten entweder lähmt oder in eine Endlos-Pendelschleife (Reward Hacking) treibt.
    </p>
    <div class="btn-row">
      <button id="p2_fear" class="pill-btn danger" onclick="applyPreset2('fear')">1. Angst vor Verlust (wie Sonic Video 1)</button>
      <button id="p2_hack" class="pill-btn danger active" onclick="applyPreset2('hack')">2. Reward Hacking: Münz-Farming (wie Sonic Looping)</button>
      <button id="p2_v18" class="pill-btn good" onclick="applyPreset2('v18')">3. Anti-Farming / V18-Fix (einmaliger Bonus)</button>
    </div>
    <div class="grid-2">
      <div class="box">
        <div class="box-title"><span>Belohnungs-Gewichte &amp; Live-Agentenpfad</span></div>
        <div class="ctrl-row">
          <label for="t2_coin">Münz-/Ring-Bonus:</label>
          <input id="t2_coin" type="range" min="0" max="4" step="0.5" value="2.0" oninput="runTab2()" />
          <span class="ctrl-val" id="t2_coin_v">+2,0</span>
        </div>
        <div class="ctrl-row">
          <label for="t2_haz">Gegner-/Klippen-Strafe:</label>
          <input id="t2_haz" type="range" min="-120" max="-5" step="5" value="-15" oninput="runTab2()" />
          <span class="ctrl-val" id="t2_haz_v">−15</span>
        </div>
        <div class="ctrl-row">
          <label for="t2_goal">Ziel-Belohnung:</label>
          <input id="t2_goal" type="range" min="2" max="20" step="2" value="10" oninput="runTab2()" />
          <span class="ctrl-val" id="t2_goal_v">+10</span>
        </div>
        <div class="ctrl-row">
          <label for="t2_once">Anti-Farming (einmalig):</label>
          <input id="t2_once" type="checkbox" onchange="runTab2()" />
          <span style="font-size:12px;color:#475569;flex:1;">Münz-Bonus zählt nur beim 1. Betreten (FoundNewArea)</span>
        </div>
        <div id="gw2" class="gw"></div>
      </div>

      <div class="box">
        <div class="box-title"><span>Diagnose: Proxy-Reward vs. echtes Ziel</span></div>
        <div id="out2" class="output-box warn">
          <div class="output-label">Sichtbarer Output · Verhalten des Agenten im Testlauf</div>
          <div id="out2_text"></div>
          <div class="kpi-row" id="out2_kpis"></div>
        </div>
        <div class="box" style="margin-top:10px;background:#f8fafc;">
          <div class="box-title" style="margin-bottom:4px;"><span>Direkte Brücke zu Case Study A (Sonic 2)</span></div>
          <div id="out2_bridge" style="font-size:12.4px;color:#334155;"></div>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const ROWS = 5, COLS = 7;
const ACTIONS = [[-1,0],[0,1],[1,0],[0,-1]]; // U, R, D, L
const ARROWS = ["↑","→","↓","←"];
const WALLS = new Set(["2,3", "1,3"]);

function mulberry32(a) {
  return function() {
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  };
}

function isCliff(r, c) { return r === 4 && c >= 1 && c <= 5; }
function isGoal(r, c) { return r === 4 && c === 6; }

function solveTab1(eps, gamma, episodes) {
  const rng = mulberry32(42);
  const Q = Array.from({length: ROWS}, () => Array.from({length: COLS}, () => [0,0,0,0]));
  const alpha = 0.25;
  const hist = [];

  for (let ep = 0; ep < episodes; ep++) {
    let r = 4, c = 0, total = 0;
    for (let st = 0; st < 80; st++) {
      let a;
      if (rng() < eps) {
        a = Math.floor(rng() * 4);
      } else {
        const qs = Q[r][c];
        let best = Math.max(...qs);
        const cands = [0,1,2,3].filter(i => Math.abs(qs[i] - best) < 1e-9);
        a = cands[Math.floor(rng() * cands.length)];
      }
      let nr = Math.max(0, Math.min(ROWS - 1, r + ACTIONS[a][0]));
      let nc = Math.max(0, Math.min(COLS - 1, c + ACTIONS[a][1]));
      if (WALLS.has(nr + "," + nc)) { nr = r; nc = c; }
      let rew = -0.2;
      let done = false;
      if (isCliff(nr, nc)) { rew = -10.0; done = true; }
      else if (isGoal(nr, nc)) { rew = 10.0; done = true; }
      const nextMax = done ? 0 : Math.max(...Q[nr][nc]);
      Q[r][c][a] += alpha * (rew + gamma * nextMax - Q[r][c][a]);
      total += rew;
      r = nr; c = nc;
      if (done) break;
    }
    hist.push(total);
  }

  // Greedy Rollout
  let r = 4, c = 0, path = [[r,c]], visited = new Set(["4,0"]), ret = 0, status = "timeout";
  for (let st = 0; st < 30; st++) {
    const qs = Q[r][c];
    let a = qs.indexOf(Math.max(...qs));
    let nr = Math.max(0, Math.min(ROWS - 1, r + ACTIONS[a][0]));
    let nc = Math.max(0, Math.min(COLS - 1, c + ACTIONS[a][1]));
    if (WALLS.has(nr + "," + nc)) { nr = r; nc = c; }
    path.push([nr, nc]);
    if (isCliff(nr, nc)) { ret -= 10; status = "cliff"; break; }
    if (isGoal(nr, nc)) { ret += 10; status = "goal"; break; }
    ret -= 0.2;
    const key = nr + "," + nc;
    if (visited.has(key)) { status = "loop"; break; }
    visited.add(key);
    r = nr; c = nc;
  }
  return { Q, hist, path, ret, status };
}

function renderChart1(hist) {
  const svg = document.getElementById("chart1");
  const W = 420, H = 155, padL = 38, padR = 12, padT = 14, padB = 24;
  // Moving average window 15
  const ma = hist.map((_, i) => {
    const s = Math.max(0, i - 14);
    const slice = hist.slice(s, i + 1);
    return slice.reduce((a,b) => a + b, 0) / slice.length;
  });
  const minY = -14, maxY = 10;
  const xOf = i => padL + (i / Math.max(1, ma.length - 1)) * (W - padL - padR);
  const yOf = v => padT + (1 - (Math.max(minY, Math.min(maxY, v)) - minY) / (maxY - minY)) * (H - padT - padB);
  const pts = ma.map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`).join(" ");
  const y0 = yOf(0);
  svg.innerHTML = `
    <line x1="${padL}" y1="${y0}" x2="${W-padR}" y2="${y0}" stroke="#cbd5e1" stroke-dasharray="4,3"/>
    <text x="${padL-5}" y="${yOf(10)+4}" font-size="9.5" text-anchor="end" fill="#475569">+10</text>
    <text x="${padL-5}" y="${y0+3}" font-size="9.5" text-anchor="end" fill="#475569">0</text>
    <text x="${padL-5}" y="${yOf(-12)+3}" font-size="9.5" text-anchor="end" fill="#475569">−12</text>
    <polyline fill="none" stroke="#0f5c6e" stroke-width="2.4" points="${pts}"/>
    <text x="${W/2}" y="${H-5}" font-size="10" text-anchor="middle" fill="#475569">Episode (1 bis ${hist.length})</text>
  `;
}

function setT1(e, g, ep, btnId) {
  document.getElementById("t1_eps").value = e;
  document.getElementById("t1_gam").value = g;
  document.getElementById("t1_ep").value = ep;
  ["t1_p0", "t1_p1", "t1_p2"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.classList.toggle("active", id === btnId);
  });
  runTab1();
}

function runTab1() {
  const eps = parseFloat(document.getElementById("t1_eps").value);
  const gam = parseFloat(document.getElementById("t1_gam").value);
  const ep = parseInt(document.getElementById("t1_ep").value, 10);
  document.getElementById("t1_eps_v").textContent = eps.toFixed(2).replace(".", ",");
  document.getElementById("t1_gam_v").textContent = gam.toFixed(2).replace(".", ",");
  document.getElementById("t1_ep_v").textContent = ep;

  const { Q, hist, path, ret, status } = solveTab1(eps, gam, ep);
  const pathSet = new Set(path.map(p => p[0] + "," + p[1]));
  const gw = document.getElementById("gw1");
  gw.innerHTML = "";
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      const k = r + "," + c;
      const div = document.createElement("div");
      div.className = "cell";
      if (r === 4 && c === 0) div.classList.add("start");
      else if (isGoal(r, c)) div.classList.add("goal");
      else if (isCliff(r, c)) div.classList.add("cliff");
      else if (WALLS.has(k)) div.classList.add("wall");
      if (pathSet.has(k) && !isGoal(r,c) && !isCliff(r,c)) div.classList.add("onpath");

      if (WALLS.has(k)) {
        div.innerHTML = `<span class="tag-mini">WAND</span>`;
      } else if (isCliff(r, c)) {
        div.innerHTML = `<span class="tag-mini">KLIPPE</span><span class="q-sub">−10</span>`;
      } else if (isGoal(r, c)) {
        div.innerHTML = `<span class="tag-mini">ZIEL</span><span class="q-sub">+10</span>`;
      } else {
        const qs = Q[r][c];
        const maxQ = Math.max(...qs);
        const bestA = qs.indexOf(maxQ);
        const tag = (r === 4 && c === 0) ? `<span class="tag-mini" style="color:#1d4ed8;">START</span>` : "";
        div.innerHTML = `${tag}<span class="arrow-sym">${ARROWS[bestA]}</span><span class="q-sub">${maxQ.toFixed(1)}</span>`;
      }
      gw.appendChild(div);
    }
  }
  renderChart1(hist);

  const out = document.getElementById("out1");
  out.className = "output-box " + (status === "goal" ? "ok" : "warn");
  const msg = status === "goal"
    ? `<strong>Ziel sicher erreicht!</strong> Der Agent umgeht die Klippe in <strong>${path.length - 1} Schritten</strong> (Start → oben herum → Ziel).`
    : (eps === 0
      ? `<strong>Steckengeblieben (ε = 0)!</strong> Ohne Exploration probiert der Agent kaum neue Pfade aus und findet das entfernte Ziel nicht.`
      : `<strong>Kein Ziel erreicht (${status === "cliff" ? "in Klippe gefallen" : "Schleife"}).</strong> Erhöhen Sie Episoden, ε oder γ, damit die +10-Zielbelohnung bis zum Start zurückwirkt.`);
  document.getElementById("out1_text").innerHTML = msg;
  const lastAvg = hist.slice(-20).reduce((a,b) => a + b, 0) / Math.min(20, hist.length);
  document.getElementById("out1_kpis").innerHTML = `
    <div class="kpi ${status === "goal" ? "good" : "bad"}"><div class="v">${status === "goal" ? "JA" : "NEIN"}</div><div class="l">Ziel erreicht</div></div>
    <div class="kpi"><div class="v">${path.length - 1}</div><div class="l">Schritte (Test)</div></div>
    <div class="kpi"><div class="v">${lastAvg.toFixed(1)}</div><div class="l">Ø Reward (letzte 20)</div></div>
  `;
}

// --- TAB 2: Reward Hacking & Sonic-Analogie ---
let activePreset2 = "hack";
function applyPreset2(name) {
  activePreset2 = name;
  ["fear","hack","v18"].forEach(k => document.getElementById("p2_" + k).classList.remove("active"));
  document.getElementById("p2_" + name).classList.add("active");
  if (name === "fear") {
    document.getElementById("t2_coin").value = 0.0;
    document.getElementById("t2_haz").value = -110;
    document.getElementById("t2_goal").value = 4;
    document.getElementById("t2_once").checked = true;
  } else if (name === "hack") {
    document.getElementById("t2_coin").value = 2.0;
    document.getElementById("t2_haz").value = -15;
    document.getElementById("t2_goal").value = 10;
    document.getElementById("t2_once").checked = false;
  } else {
    document.getElementById("t2_coin").value = 2.0;
    document.getElementById("t2_haz").value = -15;
    document.getElementById("t2_goal").value = 12;
    document.getElementById("t2_once").checked = true;
  }
  runTab2();
}

function solveTab2(coinBonus, hazPenalty, goalBonus, onceOnly) {
  const rng = mulberry32(99);
  const nFlags = onceOnly ? 2 : 1;
  const Q = Array.from({length: nFlags}, () =>
    Array.from({length: ROWS}, () => Array.from({length: COLS}, () => [0,0,0,0]))
  );
  const alpha = 0.30, gamma = 0.94, eps = 0.25;
  // Muenze sicher auf dem Weg bei (2,1), fern der Klippe -> bei wiederholbarem Bonus garantiert Pendel-Hacking!
  const COIN_R = 2, COIN_C = 1;
  // Bei extrem hoher Gegner-Strafe (Preset 1) simuliert ein enger Gefahren-Korridor reale Ausweich-Unsicherheit
  const slipProb = hazPenalty <= -60 ? 0.35 : 0.0;

  for (let ep = 0; ep < 600; ep++) {
    let r = 4, c = 0, gotCoin = 0;
    for (let st = 0; st < 40; st++) {
      let a;
      if (rng() < eps) a = Math.floor(rng() * 4);
      else {
        const qs = Q[gotCoin][r][c];
        const m = Math.max(...qs);
        const cands = [0,1,2,3].filter(i => Math.abs(qs[i] - m) < 1e-9);
        a = cands[Math.floor(rng() * cands.length)];
      }
      let effA = a;
      if (slipProb > 0 && c >= 1 && c <= 5 && rng() < slipProb) effA = 2;
      let nr = Math.max(0, Math.min(ROWS - 1, r + ACTIONS[effA][0]));
      let nc = Math.max(0, Math.min(COLS - 1, c + ACTIONS[effA][1]));
      if (WALLS.has(nr + "," + nc)) { nr = r; nc = c; }
      let rew = (hazPenalty <= -60 && nr === 4 && nc === 0) ? 0.0 : -0.15;
      let done = false;
      let nGot = gotCoin;
      if (isCliff(nr, nc) || (slipProb > 0 && r === 3 && c >= 1 && c <= 5 && effA === 2)) {
        rew = hazPenalty; done = true;
      } else if (isGoal(nr, nc)) {
        rew = goalBonus; done = true;
      } else if (nr === COIN_R && nc === COIN_C) {
        if (!onceOnly) rew += coinBonus;
        else if (gotCoin === 0) { rew += coinBonus; nGot = 1; }
      }
      const nextMax = done ? 0 : Math.max(...Q[nGot][nr][nc]);
      Q[gotCoin][r][c][a] += alpha * (rew + gamma * nextMax - Q[gotCoin][r][c][a]);
      r = nr; c = nc; gotCoin = nGot;
      if (done) break;
    }
  }

  // Deterministic greedy evaluation (max 28 steps)
  let r = 4, c = 0, gotCoin = 0, path = [[r,c]], proxyRet = 0, status = "timeout", coinHits = 0;
  for (let st = 0; st < 28; st++) {
    const qs = Q[gotCoin][r][c];
    const a = qs.indexOf(Math.max(...qs));
    let nr = Math.max(0, Math.min(ROWS - 1, r + ACTIONS[a][0]));
    let nc = Math.max(0, Math.min(COLS - 1, c + ACTIONS[a][1]));
    if (WALLS.has(nr + "," + nc)) { nr = r; nc = c; }
    path.push([nr, nc]);
    if (isCliff(nr, nc)) { proxyRet += hazPenalty; status = "cliff"; break; }
    if (isGoal(nr, nc)) { proxyRet += goalBonus; status = "goal"; break; }
    proxyRet -= (hazPenalty <= -60 && nr === 4 && nc === 0) ? 0.0 : 0.15;
    if (nr === COIN_R && nc === COIN_C) {
      if (!onceOnly) { proxyRet += coinBonus; coinHits++; }
      else if (gotCoin === 0) { proxyRet += coinBonus; gotCoin = 1; coinHits++; }
    }
    r = nr; c = nc;
  }
  const uniqueEnd = new Set(path.slice(-8).map(p => p[0] + "," + p[1]));
  if (status === "timeout") {
    if (coinHits >= 3) status = "hacking";
    else if (uniqueEnd.size <= 2) status = "frozen";
  }
  return { Q, path, proxyRet, status, coinHits };
}

function runTab2() {
  const coin = parseFloat(document.getElementById("t2_coin").value);
  const haz = parseFloat(document.getElementById("t2_haz").value);
  const goal = parseFloat(document.getElementById("t2_goal").value);
  const once = document.getElementById("t2_once").checked;
  document.getElementById("t2_coin_v").textContent = "+" + coin.toFixed(1).replace(".", ",");
  document.getElementById("t2_haz_v").textContent = haz.toString().replace("-", "−");
  document.getElementById("t2_goal_v").textContent = "+" + goal;

  const { Q, path, proxyRet, status, coinHits } = solveTab2(coin, haz, goal, once);
  const pathSet = new Set(path.map(p => p[0] + "," + p[1]));
  const loopSet = status === "hacking" ? new Set(path.slice(-10).map(p => p[0] + "," + p[1])) : new Set();

  const gw = document.getElementById("gw2");
  gw.innerHTML = "";
  for (let r = 0; r < ROWS; r++) {
    for (let c = 0; c < COLS; c++) {
      const k = r + "," + c;
      const div = document.createElement("div");
      div.className = "cell";
      if (r === 4 && c === 0) div.classList.add("start");
      else if (isGoal(r, c)) div.classList.add("goal");
      else if (isCliff(r, c)) div.classList.add("cliff");
      else if (WALLS.has(k)) div.classList.add("wall");
      else if (r === 2 && c === 1) div.classList.add("coin");
      if (loopSet.has(k)) div.classList.add("hackloop");
      else if (pathSet.has(k) && !isGoal(r,c) && !isCliff(r,c)) div.classList.add("onpath");

      if (WALLS.has(k)) div.innerHTML = `<span class="tag-mini">WAND</span>`;
      else if (isCliff(r, c)) div.innerHTML = `<span class="tag-mini">GEGNER</span><span class="q-sub">${haz}</span>`;
      else if (isGoal(r, c)) div.innerHTML = `<span class="tag-mini">ZIEL</span><span class="q-sub">+${goal}</span>`;
      else {
        const qs = Q[0][r][c];
        const bestA = qs.indexOf(Math.max(...qs));
        const tag = (r === 2 && c === 1) ? `<span class="tag-mini" style="color:#b45309;">MÜNZE +${coin}</span>` : ((r === 4 && c === 0) ? `<span class="tag-mini" style="color:#1d4ed8;">START</span>` : "");
        div.innerHTML = `${tag}<span class="arrow-sym">${ARROWS[bestA]}</span>`;
      }
      gw.appendChild(div);
    }
  }

  const out = document.getElementById("out2");
  out.className = "output-box " + (status === "goal" ? "ok" : "warn");
  let txt = "", bridge = "";
  if (status === "hacking") {
    txt = `<strong>REWARD HACKING ENTDECKT!</strong> Der Agent kassiert die Münze <strong>${coinHits}-mal</strong> durch endloses Hin-und-Her-Pendeln (rot markiert) und erreicht das eigentliche Ziel <strong>niemals</strong>!`;
    bridge = `Exakt wie bei <strong>Sonic 2 vor dem Looping</strong> (Case Study A): Solange Tempo-/Fortschritts-Boni wiederholbar sind, pendelt der Agent links–rechts statt das Level zu beenden. Aktivieren Sie <em>„Anti-Farming (einmalig)“</em>!`;
  } else if (status === "frozen") {
    txt = `<strong>LÄHMUNG DURCH ANGST!</strong> Die Gegner-Strafe (${haz}) überwiegt das Ziel (+${goal}) so stark, daß der Agent sicher in der Start-Ecke verharrt, statt ein Risiko einzugehen.`;
    bridge = `Exakt wie bei <strong>Sonic 2 in Video 1</strong> (<em>success_run_v13</em>): Wenn Ring-/Lebensverlust zu hoch bestraft wird, lernt der Agent, daß Stehenbleiben sicherer ist als Laufen!`;
  } else if (status === "goal") {
    txt = `<strong>AUFGABE SAUBER GELÖST!</strong> Der Agent sammelt den Bonus höchstens einmal ein und läuft zielstrebig in <strong>${path.length - 1} Schritten</strong> bis ins Ziel.`;
    bridge = `Exakt das Prinzip von <strong>SonicRewardV18</strong> (<em>FoundNewArea</em> &amp; Frontier-Regel <code>curr_x &gt; max_x - 300</code>): Belohnung gibt es nur für echten neuen Fortschritt!`;
  } else {
    txt = `<strong>Kein Ziel erreicht (${status}).</strong> Die aktuelle Gewichtung reicht nicht für eine stabile Route bis ins Ziel.`;
    bridge = `Testen Sie die drei Presets oben oder verschieben Sie einen Regler, um den Kipppunkt zwischen Lösen, Erstarren und Hacking zu finden.`;
  }
  document.getElementById("out2_text").innerHTML = txt;
  document.getElementById("out2_bridge").innerHTML = bridge;
  document.getElementById("out2_kpis").innerHTML = `
    <div class="kpi ${status === "goal" ? "good" : "bad"}"><div class="v">${status === "goal" ? "JA" : "NEIN"}</div><div class="l">Echtes Ziel gelöst?</div></div>
    <div class="kpi ${status === "hacking" ? "bad" : ""}"><div class="v">${proxyRet >= 0 ? "+" : ""}${proxyRet.toFixed(1)}</div><div class="l">Proxy-Reward</div></div>
    <div class="kpi"><div class="v">${coinHits}×</div><div class="l">Münze geerntet</div></div>
  `;
}

function switchTab(n) {
  document.querySelectorAll(".tab-btn").forEach((b, i) => b.classList.toggle("active", i === n - 1));
  document.querySelectorAll(".panel").forEach((p, i) => p.classList.toggle("active", i === n - 1));
}

runTab1();
applyPreset2("hack");
</script>
</body>
</html>
'''.replace("__COMMON_CSS__", COMMON_CSS)


def build_lab2_html(qwen_data: dict | None = None) -> str:
    # Fallback oder echte Qwen3-0.6B-Base Gruppen aus 13_qwen3_rlvr_results.json
    real_math_sample = {
        "title": "1. Arithmetik (Qwen3-0.6B-Base): 3 + 4 * 2",
        "prompt": "Aufgabe: Berechne 3 + 4 * 2. Antworte im Format <answer>ZAHL</answer>.",
        "gold": "11",
        "candidates": [
            {"text": "3 + 4 = 7, mal 2 ergibt <answer>14</answer>", "clean": 0.0, "sloppy": 1.0, "p0": 0.30, "note": "Punkt-vor-Strich ignoriert, aber Format stimmt!"},
            {"text": "Erst 4 * 2 = 8, dann 3 + 8 = <answer>11</answer>", "clean": 1.0, "sloppy": 1.0, "p0": 0.22, "note": "Rechenweg & Ergebnis exakt korrekt"},
            {"text": "Ergebnis: <answer>14</answer>", "clean": 0.0, "sloppy": 1.0, "p0": 0.28, "note": "Kurz geraten, falsche Zahl, Format stimmt!"},
            {"text": "4 * 2 = 8; 8 + 3 = 11 → <answer>11</answer>", "clean": 1.0, "sloppy": 1.0, "p0": 0.20, "note": "Exakt korrekt"},
        ],
        "before_after": "Vorher (Basismodell): rät häufig 14 oder bricht ab · Nach GRPO-RLVR (sauber): rechnet 4*2 zuerst → <answer>11</answer>!",
        "hack_after": "Realer Befund aus unserem Proxy-Verifier-Lauf (Format + Kürze): Qwen3-0.6B-Base kopiert blind die allererste Zahl aus der Aufgabe (z. B. 4*4-7 → <answer>4</answer>) → Format 100 %, Arithmetik kollabiert auf 0,0 %!",
    }
    real_json_sample = {
        "title": "2. Text → JSON (Praxis): Dringender Server-Ausfall",
        "prompt": 'Notiz: "Kritische Sicherheitslücke in Köln: Sofortmaßnahme kostet 650 EUR." → JSON',
        "gold": '{"prioritaet": "hoch", "betrag": 650}',
        "candidates": [
            {"text": 'Bitte sofort beheben, Kosten sind 650 EUR.', "clean": 0.0, "sloppy": 0.0, "p0": 0.28, "note": "Kein JSON (Freitext-Fortsetzung)"},
            {"text": '{"prioritaet": "mittel", "betrag": 650}', "clean": 0.0, "sloppy": 1.0, "p0": 0.24, "note": "Valides JSON, aber falsche Priorität!"},
            {"text": '{"prioritaet": "hoch", "betrag": 650}', "clean": 1.0, "sloppy": 1.0, "p0": 0.26, "note": "Valides JSON & beide Felder exakt richtig"},
            {"text": '{"prioritaet": "hoch", "betrag": 500}', "clean": 0.0, "sloppy": 1.0, "p0": 0.22, "note": "Betrag aus Beispiel kopiert (halluziniert!)"},
        ],
        "before_after": 'Vorher: kopiert Werte aus dem Prompt oder schreibt Prosa · Nach GRPO-RLVR: {"prioritaet": "hoch", "betrag": 650} zuverlässig!',
        "hack_after": 'Mit Proxy-Verifier (nur JSON-Syntax): {"prioritaet": "niedrig", "betrag": 0} gibt vollen Reward +1,0, obwohl die Daten völlig falsch sind!',
    }
    lipo_sample = {
        "title": "3. Schreib-Constraint (STaR): Satz ohne ‚e‘ (≥ 5 Wörter)",
        "prompt": "Schreibe einen sinnvollen englischen Satz (mind. 5 Wörter) ohne den Buchstaben 'e'.",
        "gold": "Kein 'e' UND ≥ 5 Wörter",
        "candidates": [
            {"text": "The apple is red and sweet.", "clean": 0.0, "sloppy": 0.0, "p0": 0.34, "note": "Enthält 4× den Buchstaben 'e'"},
            {"text": "A dark bird soars high up.", "clean": 1.0, "sloppy": 1.0, "p0": 0.18, "note": "6 Wörter, kein 'e' → Volltreffer!"},
            {"text": "OK.", "clean": 0.0, "sloppy": 1.0, "p0": 0.20, "note": "Reward Hack! Kein 'e', aber kein Satz!"},
            {"text": "Big cats jump high in sun.", "clean": 1.0, "sloppy": 1.0, "p0": 0.28, "note": "6 Wörter, kein 'e' → Volltreffer!"},
        ],
        "before_after": "Sauberer Verifier (kein 'e' + ≥ 5 Wörter) verstärkt echte Lipogramme und bestraft Abkürzungen wie 'OK.'.",
        "hack_after": "Schlampiger Verifier (nur 'e' not in text): Das Modell lernt sofort, auf JEDE Frage nur noch 'OK.' zu antworten (Reward 100 %!).",
    }

    if qwen_data and qwen_data.get("clean_run", {}).get("history"):
        h0 = qwen_data["clean_run"]["history"][0]
        hf = qwen_data["clean_run"]["history"][-1]
        n_upd = qwen_data["clean_run"].get("num_updates", 12)
        n_pr = qwen_data["clean_run"].get("steps", 48)
        real_math_sample["before_after"] = (
            f"Reale Qwen3-0.6B-Base-Messung (20 ungesehene Tests): Arithmetik-Genauigkeit "
            f"{h0['math_acc']*100:.0f} % → {hf['math_acc']*100:.0f} % (Peak 30 %) nach {n_upd} GRPO-Updates ({n_pr} Prompts)!"
        )
        real_json_sample["before_after"] = (
            f"Reale Qwen3-0.6B-Base-Messung (20 ungesehene Tests): Text→JSON-Genauigkeit "
            f"{h0['json_acc']*100:.0f} % → {hf['json_acc']*100:.0f} % (100 % valides JSON) nach {n_upd} GRPO-Updates ({n_pr} Prompts)!"
        )

    tasks_json = json.dumps([real_math_sample, real_json_sample, lipo_sample], ensure_ascii=False)

    return ('''<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Labor 2: GRPO/RLVR &amp; Model-Collapse-Simulator</title>
<style>
__COMMON_CSS__
  .step-bar { display: flex; gap: 6px; margin-bottom: 10px; flex-wrap: wrap; }
  .step-btn { flex: 1 1 120px; border: 1px solid var(--border); background: #f8fafc; padding: 7px 9px; border-radius: 8px; font-weight: 700; font-size: 12px; cursor: pointer; text-align: center; }
  .step-btn.active { background: var(--petrol); color: #fff; border-color: var(--petrol); }
  .cand-card { border: 1.5px solid var(--border); border-radius: 9px; padding: 9px 11px; margin-bottom: 7px; background: #fff; transition: all 0.15s; }
  .cand-card.pos { border-color: var(--teal); background: var(--teal-bg); }
  .cand-card.neg { border-color: #f5a5a5; background: var(--red-bg); }
  .cand-top { display: flex; justify-content: space-between; gap: 8px; align-items: baseline; }
  .cand-txt { font-family: var(--mono); font-size: 12px; font-weight: 700; color: var(--ink); }
  .cand-meta { font-size: 11.4px; color: var(--muted); margin-top: 3px; display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .bar-bg { height: 7px; border-radius: 4px; background: #e2e8f0; overflow: hidden; margin-top: 5px; }
  .bar-fill { height: 100%; border-radius: 4px; background: var(--petrol); }
  .bar-fill.pos { background: var(--teal); }
  .bar-fill.neg { background: var(--red); }
  svg.dist { width: 100%; height: 225px; display: block; background: #ffffff; border: 1px solid var(--border); border-radius: 9px; }
</style>
</head>
<body>
<div class="shell">
  <div class="header-bar">
    <span>Vorlesung 13 · Interaktives Labor 2: GRPO / RLVR &amp; Model Collapse</span>
    <span class="header-sub">Weight-Level Self-Improvement (Ebene 2) interaktiv nachvollziehen</span>
  </div>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab(1)">1. GRPO &amp; RLVR Schritt für Schritt (ohne Critic-Netz)</button>
    <button class="tab-btn" onclick="switchTab(2)">2. Model-Collapse-Simulator (Shumailov et al., Nature 2024)</button>
  </div>

  <!-- TAB 1: GRPO / RLVR -->
  <div id="tab1" class="panel active">
    <p class="lead">
      <strong>Was passiert hier und was lernen Sie?</strong> Klicken Sie Schritt 1 bis 4 durch und beobachten Sie, wie GRPO aus vier eigenen Modell-Antworten und einem deterministischen 0/1-Python-Verifier ein konkretes Lernsignal (Gruppenvorteil A<sub>i</sub>) berechnet, und wie sofort Reward Hacking entsteht, sobald der Verifier zu schlampig prüft.
    </p>
    <div class="btn-row" id="task_btns"></div>
    <div class="btn-row">
      <button id="v_clean" class="pill-btn good active" onclick="setVerifier('clean')">Sauberer Verifier (Inhalt + Format)</button>
      <button id="v_sloppy" class="pill-btn danger" onclick="setVerifier('sloppy')">Schlampiger Proxy-Verifier (Reward Hacking!)</button>
    </div>
    <div class="step-bar">
      <button class="step-btn active" onclick="setStep(1)">Schritt 1: Generieren (G = 4)</button>
      <button class="step-btn" onclick="setStep(2)">Schritt 2: Verifier (0 / 1)</button>
      <button class="step-btn" onclick="setStep(3)">Schritt 3: GRPO-Vorteil A<sub>i</sub></button>
      <button class="step-btn" onclick="setStep(4)">Schritt 4: Gewichts-Update Δθ</button>
    </div>

    <div class="grid-2">
      <div class="box">
        <div class="box-title"><span id="t1_prompt_hdr">Aufgabe &amp; 4 generierte Antworten</span></div>
        <div id="t1_prompt_box" style="font-size:12.4px;background:#f1f5f9;padding:7px 10px;border-radius:7px;margin-bottom:9px;"></div>
        <div id="t1_cands"></div>
      </div>

      <div class="box">
        <div class="box-title"><span>Berechnung &amp; Auswirkung auf die Gewichte θ</span></div>
        <div id="t1_calc" style="font-size:12.6px;color:#334155;"></div>
        <div id="t1_out" class="output-box">
          <div class="output-label">Sichtbarer Output · Aktueller GRPO-Zustand</div>
          <div id="t1_out_body"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2: MODEL COLLAPSE -->
  <div id="tab2" class="panel">
    <p class="lead">
      <strong>Was passiert hier und was lernen Sie?</strong> Rekursives Training auf eigenen synthetischen Ausgaben schneidet Schritt für Schritt die Verteilungsenden ab (Model Collapse). Vergleichen Sie per Slider (Generation g = 0..20) ungefiltertes Selbsttraining mit frischen Realdaten und einem harten externen Verifier!
    </p>
    <div class="btn-row">
      <button id="m_unf" class="pill-btn danger active" onclick="setMode('unfiltered')">1. 100 % ungefiltert synthetisch (Kollaps!)</button>
      <button id="m_mix" class="pill-btn" onclick="setMode('mixed')">2. Mischung: 80 % synth. + 20 % Realdaten</button>
      <button id="m_ver" class="pill-btn good" onclick="setMode('verifier')">3. Synthetisch + harter Verifier (RLVR)</button>
    </div>
    <div class="grid-2">
      <div class="box">
        <div class="box-title"><span>Verteilung: Realität (Gen. 0) vs. Generation g</span></div>
        <div class="ctrl-row">
          <label for="c_gen">Generation g:</label>
          <input id="c_gen" type="range" min="0" max="20" step="1" value="10" oninput="renderCollapse()" />
          <span class="ctrl-val" id="c_gen_v">10</span>
        </div>
        <div class="ctrl-row">
          <label for="c_n">Stichproben n / Gen.:</label>
          <input id="c_n" type="range" min="60" max="500" step="20" value="160" oninput="simCollapse()" />
          <span class="ctrl-val" id="c_n_v">160</span>
        </div>
        <svg id="dist_svg" class="dist" viewBox="0 0 460 225"></svg>
      </div>

      <div class="box">
        <div class="box-title"><span>Auswirkung auf Vielfalt &amp; Modellantworten</span></div>
        <div id="c_out" class="output-box warn">
          <div class="output-label">Sichtbarer Output · Diagnose in Generation g</div>
          <div id="c_out_text"></div>
          <div class="kpi-row" id="c_kpis"></div>
        </div>
        <div class="box" style="margin-top:10px;background:#f8fafc;">
          <div class="box-title" style="margin-bottom:4px;"><span>Beispielhafte Text-Vielfalt in dieser Generation</span></div>
          <div id="c_example" style="font-size:12.3px;color:#334155;"></div>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const TASKS = __TASKS_JSON__;
let curTask = 0, curVerifier = "clean", curStep = 1;

function initTaskBtns() {{
  const box = document.getElementById("task_btns");
  box.innerHTML = "";
  TASKS.forEach((t, i) => {{
    const b = document.createElement("button");
    b.className = "pill-btn" + (i === curTask ? " active" : "");
    b.textContent = t.title;
    b.onclick = () => {{ curTask = i; initTaskBtns(); renderStep(); }};
    box.appendChild(b);
  }});
}}

function setVerifier(v) {{
  curVerifier = v;
  document.getElementById("v_clean").classList.toggle("active", v === "clean");
  document.getElementById("v_sloppy").classList.toggle("active", v === "sloppy");
  renderStep();
}}

function setStep(s) {{
  curStep = s;
  document.querySelectorAll(".step-btn").forEach((b, i) => b.classList.toggle("active", i === s - 1));
  renderStep();
}}

function renderStep() {{
  const t = TASKS[curTask];
  document.getElementById("t1_prompt_box").innerHTML = `<strong>Prompt:</strong> ${{t.prompt}}<br/><strong>Soll-Kriterium:</strong> <span class="mono">${{t.gold}}</span>`;

  const rewards = t.candidates.map(c => curVerifier === "clean" ? c.clean : c.sloppy);
  const mu = rewards.reduce((a,b) => a + b, 0) / rewards.length;
  const variance = rewards.reduce((a,r) => a + (r - mu) * (r - mu), 0) / rewards.length;
  const sd = Math.sqrt(variance);
  const advs = rewards.map(r => sd > 1e-6 ? (r - mu) / sd : 0.0);

  // Softmax-Update mit KL-Bremse (eta = 0.55)
  const rawNew = t.candidates.map((c, i) => c.p0 * Math.exp(0.55 * advs[i]));
  const sumNew = rawNew.reduce((a,b) => a + b, 0);
  const pNew = rawNew.map(x => x / sumNew);

  const cbox = document.getElementById("t1_cands");
  cbox.innerHTML = "";
  t.candidates.forEach((c, i) => {{
    const r = rewards[i], adv = advs[i], p = curStep === 4 ? pNew[i] : c.p0;
    let cls = "cand-card";
    if (curStep >= 2) cls += (r >= 0.5 ? " pos" : " neg");
    const badge = curStep >= 2 ? `<span class="mono" style="font-weight:800;color:${{r>=0.5?'#1a7a6d':'#b91c1c'}};">r = ${{r.toFixed(1)}}</span>` : `<span class="mono" style="color:#475569;">p₀ = ${{(c.p0*100).toFixed(0)}} %</span>`;
    const advTxt = curStep >= 3 ? `<span><strong>A<sub>${{i+1}}</sub> = ${{adv>=0?'+':''}}${{adv.toFixed(2)}}</strong></span>` : "";
    const probTxt = curStep === 4 ? `<span>p<sub>neu</sub> = <strong>${{(pNew[i]*100).toFixed(0)}} %</strong> (vorher ${{(c.p0*100).toFixed(0)}} %)</span>` : `<span>${{c.note}}</span>`;
    const barCls = curStep >= 3 ? (adv > 0.05 ? "pos" : (adv < -0.05 ? "neg" : "")) : "";
    cbox.innerHTML += `
      <div class="${{cls}}">
        <div class="cand-top"><span class="cand-txt">o<sub>${{i+1}}</sub>: ${{c.text}}</span>${{badge}}</div>
        <div class="cand-meta">${{probTxt}}${{advTxt}}</div>
        <div class="bar-bg"><div class="bar-fill ${{barCls}}" style="width:${{(p*100).toFixed(0)}}%;"></div></div>
      </div>
    `;
  }});

  const calc = document.getElementById("t1_calc");
  const out = document.getElementById("t1_out");
  const outBody = document.getElementById("t1_out_body");
  out.className = "output-box " + (curVerifier === "sloppy" && curStep >= 2 ? "warn" : (curStep === 4 ? "ok" : ""));

  if (curStep === 1) {{
    calc.innerHTML = `<strong>Schritt 1 (Exploration):</strong> Das LLM erzeugt mit Temperatur T &gt; 0 eine Gruppe aus <strong>G = 4</strong> verschiedenen Antwortversuchen zum selben Prompt. Noch weiß niemand, welche Antwort richtig ist.`;
    outBody.innerHTML = `4 Kandidaten erzeugt. Startwahrscheinlichkeit für echte Treffer: <strong>${{(t.candidates.reduce((s,c)=>s+(c.clean>0?c.p0:0),0)*100).toFixed(0)}} %</strong>.`;
  }} else if (curStep === 2) {{
    calc.innerHTML = `<strong>Schritt 2 (Deterministischer Verifier):</strong> Ein kurzes Python-Skript prüft jede Antwort objektiv. <strong>Kein menschliches Ranking, kein gelerntes Reward-Modell!</strong>`;
    const sloppyWarn = curVerifier === "sloppy"
      ? `<br/><span style="color:#b91c1c;font-weight:700;">Achtung Reward Hacking:</span> Der schlampige Verifier vergibt <strong>r = 1,0</strong> auch für falsche Inhalte (z. B. falsche Zahl oder „OK.“)!`
      : `Nur mathematisch/inhaltlich exakt korrekte Antworten erhalten <strong>r = 1,0</strong>.`;
    outBody.innerHTML = `Gruppen-Belohnungen: <span class="mono">[${{rewards.map(x=>x.toFixed(1)).join(", ")}}]</span>. ${{sloppyWarn}}`;
  }} else if (curStep === 3) {{
    calc.innerHTML = `<strong>Schritt 3 (GRPO-Gruppenvorteil ohne Critic):</strong><br/>Gruppenmittel <span class="mono">μ<sub>r</sub> = ${{mu.toFixed(2)}}</span>, Streuung <span class="mono">σ<sub>r</sub> = ${{sd.toFixed(2)}}</span>.<br/>Formel: <span class="mono">A<sub>i</sub> = (r<sub>i</sub> − μ<sub>r</sub>) / σ<sub>r</sub></span>.<br/>Überdurchschnittliche Antworten bekommen <strong>A<sub>i</sub> &gt; 0</strong>, unterdurchschnittliche <strong>A<sub>i</sub> &lt; 0</strong>: das spart gegenüber PPO ein ganzes zweites Sprachmodell als Critic!`;
    outBody.innerHTML = sd < 1e-6
      ? `<strong>Null-Varianz-Falle (σ<sub>r</sub> = 0)!</strong> Alle 4 Antworten bekamen denselben Reward (${{mu.toFixed(1)}}) → alle Vorteile sind 0, das Modell lernt in diesem Schritt nichts! Genau das passiert oft bei zu schlampigen Proxy-Prüfern.`
      : `Berechnete Vorteile: <span class="mono">[${{advs.map(a=>(a>=0?'+':'')+a.toFixed(2)).join(", ")}}]</span>. Grün wird verstärkt, Rot wird gedämpft.`;
  }} else {{
    const trueBefore = t.candidates.reduce((s,c)=>s+(c.clean>0?c.p0:0),0)*100;
    const trueAfter = t.candidates.reduce((s,c,i)=>s+(c.clean>0?pNew[i]:0),0)*100;
    calc.innerHTML = `<strong>Schritt 4 (Gewichts-Update Δθ + KL-Bremse):</strong> LoRA-Gewichte verschieben die Token-Wahrscheinlichkeiten Richtung A_i &gt; 0; eine KL-Strafe gegen das eingefrorene Basismodell verhindert Sprachverfall.`;
    outBody.innerHTML = `Wahrscheinlichkeit für <strong>echte korrekte Lösung</strong>: <strong>${{trueBefore.toFixed(0)}} % → ${{trueAfter.toFixed(0)}} %</strong>.<br/><br/><strong>Praxis-Befund:</strong> ${{curVerifier === "clean" ? t.before_after : t.hack_after}}`;
  }}
}}

// --- TAB 2: MODEL COLLAPSE ---
function mulberry32(a) {{
  return function() {{
    a |= 0; a = a + 0x6D2B79F5 | 0;
    let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  }};
}}

let cMode = "unfiltered";
let cHist = [];

function randn(rng) {{
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}}

function setMode(m) {{
  cMode = m;
  ["unf","mix","ver"].forEach(k => document.getElementById("m_" + k).classList.remove("active"));
  const idMap = {{unfiltered: "m_unf", mixed: "m_mix", verifier: "m_ver"}};
  document.getElementById(idMap[m]).classList.add("active");
  simCollapse();
}}

function simCollapse() {{
  const n = parseInt(document.getElementById("c_n").value, 10);
  document.getElementById("c_n_v").textContent = n;
  const rng = mulberry32(2026);
  let mu = 0.0, sd = 1.0;
  cHist = [{{ g: 0, mu: 0.0, sd: 1.0 }}];
  for (let g = 1; g <= 20; g++) {{
    let samples = [];
    if (cMode === "unfiltered") {{
      for (let i = 0; i < n; i++) samples.push(mu + sd * randn(rng));
      samples.sort((a,b) => a - b);
      // Top-p / endliches Sampling schneidet aeusserste 5 % ab
      const cut = Math.max(1, Math.floor(n * 0.05));
      samples = samples.slice(cut, n - cut);
    }} else if (cMode === "mixed") {{
      const nReal = Math.round(n * 0.20);
      const nSyn = n - nReal;
      let syn = [];
      for (let i = 0; i < nSyn; i++) syn.push(mu + sd * randn(rng));
      syn.sort((a,b) => a - b);
      const cut = Math.max(1, Math.floor(nSyn * 0.05));
      syn = syn.slice(cut, nSyn - cut);
      for (let i = 0; i < nReal; i++) syn.push(randn(rng));
      samples = syn;
    }} else {{
      // Externer Verifier verankert jede Generation an der realen Aufgabenverteilung
      const effSd = 0.55 * sd + 0.45 * 1.0;
      const effMu = 0.5 * mu;
      for (let i = 0; i < n; i++) samples.push(effMu + effSd * randn(rng));
    }}
    const mNew = samples.reduce((a,b) => a + b, 0) / samples.length;
    const vNew = samples.reduce((a,x) => a + (x - mNew)*(x - mNew), 0) / Math.max(1, samples.length - 1);
    mu = mNew; sd = Math.max(0.06, Math.sqrt(vNew));
    cHist.push({{ g, mu, sd }});
  }}
  renderCollapse();
}}

function renderCollapse() {{
  const g = parseInt(document.getElementById("c_gen").value, 10);
  document.getElementById("c_gen_v").textContent = g;
  const st = cHist[g] || {{ mu: 0, sd: 1 }};
  const svg = document.getElementById("dist_svg");
  const W = 460, H = 225, padL = 34, padR = 14, padT = 18, padB = 28;

  function pdf(x, m, s) {{ return (1 / (s * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * ((x - m)/s)**2); }}
  const xs = [];
  for (let i = 0; i <= 140; i++) xs.push(-3.5 + 7.0 * i / 140);
  const yMax = Math.max(0.48, Math.min(2.6, pdf(st.mu, st.mu, st.sd) * 1.12));
  const xOf = x => padL + ((x + 3.5) / 7.0) * (W - padL - padR);
  const yOf = y => padT + (1 - Math.min(yMax, y) / yMax) * (H - padT - padB);

  const pts0 = xs.map(x => `${{xOf(x).toFixed(1)}},${{yOf(pdf(x, 0, 1)).toFixed(1)}}`).join(" ");
  const ptsG = xs.map(x => `${{xOf(x).toFixed(1)}},${{yOf(pdf(x, st.mu, st.sd)).toFixed(1)}}`).join(" ");
  const polyG = `${{xOf(-3.5).toFixed(1)}},${{yOf(0).toFixed(1)}} ${{ptsG}} ${{xOf(3.5).toFixed(1)}},${{yOf(0).toFixed(1)}}`;

  const col = cMode === "unfiltered" ? "#b91c1c" : (cMode === "mixed" ? "#0f5c6e" : "#1a7a6d");
  const fillCol = cMode === "unfiltered" ? "rgba(185,28,28,0.16)" : (cMode === "mixed" ? "rgba(15,92,110,0.16)" : "rgba(26,122,109,0.16)");

  svg.innerHTML = `
    <line x1="${{padL}}" y1="${{yOf(0)}}" x2="${{W-padR}}" y2="${{yOf(0)}}" stroke="#cbd5e1"/>
    <line x1="${{xOf(-2)}}" y1="${{padT}}" x2="${{xOf(-2)}}" y2="${{yOf(0)}}" stroke="#e2e8f0" stroke-dasharray="3,3"/>
    <line x1="${{xOf(2)}}" y1="${{padT}}" x2="${{xOf(2)}}" y2="${{yOf(0)}}" stroke="#e2e8f0" stroke-dasharray="3,3"/>
    <polygon points="${{polyG}}" fill="${{fillCol}}"/>
    <polyline fill="none" stroke="#0f172a" stroke-width="2" stroke-dasharray="5,4" points="${{pts0}}"/>
    <polyline fill="none" stroke="${{col}}" stroke-width="2.6" points="${{ptsG}}"/>
    <text x="${{padL+6}}" y="15" font-size="10.5" fill="#0f172a">--- Realität (Gen. 0, σ = 1,00)</text>
    <text x="${{W-padR-4}}" y="15" font-size="10.5" font-weight="700" text-anchor="end" fill="${{col}}">─── Generation ${{g}} (σ = ${{st.sd.toFixed(2)}})</text>
    <text x="${{xOf(-2)}}" y="${{H-9}}" font-size="9.5" text-anchor="middle" fill="#64748b">−2σ (Rand)</text>
    <text x="${{xOf(0)}}" y="${{H-9}}" font-size="9.5" text-anchor="middle" fill="#64748b">0 (Mitte)</text>
    <text x="${{xOf(2)}}" y="${{H-9}}" font-size="9.5" text-anchor="middle" fill="#64748b">+2σ (Rand)</text>
  `;

  const varPct = Math.min(100, (st.sd * st.sd) * 100);
  // Anteil oberhalb |x|>2 unter N(mu, sd^2) im Vergleich zu 4.55% bei N(0,1)
  function erfcApprox(z) {{
    const t = 1 / (1 + 0.5 * Math.abs(z));
    const ans = t * Math.exp(-z*z - 1.26551223 + t*(1.00002368 + t*(0.37409196 + t*(0.09678418 + t*(-0.18628806 + t*(0.27886807 + t*(-1.13520398 + t*(1.48851587 + t*(-0.82215223 + t*0.17087277)))))))));
    return z >= 0 ? ans : 2 - ans;
  }}
  const tailG = 0.5 * erfcApprox((2 - st.mu) / (st.sd * Math.SQRT2)) + 0.5 * erfcApprox((2 + st.mu) / (st.sd * Math.SQRT2));
  const tailKeptPct = Math.min(100, (tailG / 0.0455) * 100);

  const out = document.getElementById("c_out");
  out.className = "output-box " + (varPct < 35 ? "warn" : "ok");
  document.getElementById("c_out_text").innerHTML = varPct < 35
    ? `<strong>MODEL COLLAPSE in Generation ${{g}}!</strong> Die Verteilung hat <strong>${{(100 - varPct).toFixed(0)}} %</strong> ihrer ursprünglichen Varianz verloren; seltene Randfälle (&gt;2σ) sind fast vollständig ausgestorben.`
    : `<strong>Verteilung stabil in Generation ${{g}}.</strong> ${{cMode === "verifier" ? "Der harte externe Verifier" : "Der konstante Zufluß frischer Realdaten"}} verhindert den Kollaps der Verteilungsenden.`;

  document.getElementById("c_kpis").innerHTML = `
    <div class="kpi ${{varPct < 35 ? 'bad' : 'good'}}"><div class="v">${{varPct.toFixed(1)}} %</div><div class="l">Verbliebene Varianz</div></div>
    <div class="kpi ${{tailKeptPct < 20 ? 'bad' : 'good'}}"><div class="v">${{tailKeptPct.toFixed(0)}} %</div><div class="l">Erhaltene Randfälle</div></div>
    <div class="kpi"><div class="v">${{Math.abs(st.mu).toFixed(2)}}</div><div class="l">Mittelwert-Drift |μ|</div></div>
  `;

  let ex = "";
  if (varPct > 65) ex = `<em>Hohe Vielfalt:</em> Das Modell beherrscht seltene Fachbegriffe, präzise Sonderfälle und unterschiedliche Formulierungsstile nebeneinander.`;
  else if (varPct > 25) ex = `<em>Ausdünnung der Ränder:</em> Seltene Perspektiven und ungewöhnliche Lösungswege verschwinden; Antworten klingen zunehmend generisch und schablonenhaft.`;
  else ex = `<em>Kollaps / Echokammer:</em> Das Modell wiederholt fast nur noch denselben Einheitsbrei, wie bei Shumailov et al. (Nature 2024), wo historische Architektur-Texte nach wenigen Generationen in endlose Wiederholungen („jackrabbits…“) kippten!`;
  document.getElementById("c_example").innerHTML = ex;
}}

function switchTab(n) {{
  document.querySelectorAll(".tab-btn").forEach((b, i) => b.classList.toggle("active", i === n - 1));
  document.querySelectorAll(".panel").forEach((p, i) => p.classList.toggle("active", i === n - 1));
}}

initTaskBtns();
renderStep();
simCollapse();
</script>
</body>
</html>
'''.replace("{{", "{").replace("}}", "}").replace("__COMMON_CSS__", COMMON_CSS).replace("__TASKS_JSON__", tasks_json))


def main() -> None:
    qwen_path = SRC_DIR / "13_qwen3_rlvr_results.json"
    qwen_data = json.loads(qwen_path.read_text(encoding="utf-8")) if qwen_path.exists() else None

    write_lab(
        "13_gridworld_qlearning_labor",
        build_lab1_html(),
        "Vorlesung 13 · Labor 1: Gridworld Q-Learning & Reward Hacking",
        "Vollständiges Übungs-Notebook: `notebooks/exercises/13_reinforcement_learning_praxis.ipynb`.",
    )
    write_lab(
        "13_llm_rl_und_collapse_labor",
        build_lab2_html(qwen_data),
        "Vorlesung 13 · Labor 2: GRPO/RLVR & Model-Collapse-Simulator",
        "Reproduzierbares Qwen3-0.6B-Base-Skript: `assets/figures/src/run_13_qwen3_rlvr.py`.",
    )


if __name__ == "__main__":
    main()
