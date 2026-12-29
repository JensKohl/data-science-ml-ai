#!/usr/bin/env python3
"""
Erzeugt die beiden interaktiven Browser-Labore fuer Vorlesung 13:
  1. 13_gridworld_qlearning_labor (Tab 1: Q-Learning live, Tab 2: Reward Hacking & Anti-Farming)
  2. 13_llm_rl_und_collapse_labor (Tab 1: GRPO/RLVR 4-Schritte-Stepper, Tab 2: Model-Collapse-Simulator)

Schreibt HTML in web/public/marimo/<slug>/index.html + slides/public/marimo/<slug>/index.html
sowie Marimo-Stubs in notebooks/marimo/<slug>.py.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = Path(__file__).resolve().parent


def write_lab(slug: str, html: str, stub_title: str, stub_desc: str, lang: str = "de") -> None:
    for base in (ROOT / "web" / "public" / "marimo", ROOT / "slides" / "public" / "marimo"):
        d = (base / "en" / slug) if lang == "en" else (base / slug)
        d.mkdir(parents=True, exist_ok=True)
        (d / "index.html").write_text(html, encoding="utf-8")
    # Sync standalone Marimo .py app into web/public/notebooks/{,en/}marimo/ if present
    py_src = (ROOT / "notebooks" / "en" / "marimo" / f"{slug}.py") if lang == "en" else (ROOT / "notebooks" / "marimo" / f"{slug}.py")
    if py_src.exists():
        py_dst = (ROOT / "web" / "public" / "notebooks" / "en" / "marimo" / f"{slug}.py") if lang == "en" else (ROOT / "web" / "public" / "notebooks" / "marimo" / f"{slug}.py")
        py_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(py_src, py_dst)
    prefix = "en/" if lang == "en" else ""
    print(f"Wrote lab HTML {prefix}{slug}")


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

  /* Kompakter 1-Seiten-Modus fuer Slidev (?embed=slide): passt ohne Scrollbalken in 880x425 */
  body.slide-embed { padding: 3px 5px; font-size: 10.8px; line-height: 1.24; overflow: hidden; background: #ffffff; }
  body.slide-embed .shell { border-radius: 8px; box-shadow: none; }
  body.slide-embed .header-bar { display: none; }
  body.slide-embed .tabs { padding: 4px 6px; gap: 4px; }
  body.slide-embed .tab-btn { padding: 3px 7px; font-size: 10.6px; border-radius: 6px; }
  body.slide-embed .panel { padding: 5px 7px 5px; }
  body.slide-embed .lead { display: none; }
  body.slide-embed .grid-2 { gap: 7px; }
  body.slide-embed .box { padding: 6px 7px; border-radius: 7px; }
  body.slide-embed .box-title { font-size: 10.6px; margin: 0 0 3px; }
  body.slide-embed .ctrl-row { margin-bottom: 2px; font-size: 10.4px; gap: 5px; }
  body.slide-embed .ctrl-row label { min-width: 110px; }
  body.slide-embed .ctrl-val { min-width: 36px; font-size: 10.4px; }
  body.slide-embed .btn-row { gap: 3px; margin-bottom: 4px; }
  body.slide-embed .pill-btn { padding: 2px 6px; font-size: 9.8px; border-radius: 5px; }
  body.slide-embed .output-box { padding: 5px 7px; margin-top: 4px; border-radius: 7px; font-size: 10.3px; }
  body.slide-embed .output-label { font-size: 9.2px; margin-bottom: 1px; }
  body.slide-embed .kpi-row { gap: 4px; margin-top: 3px; }
  body.slide-embed .kpi { padding: 2px 4px; border-radius: 5px; }
  body.slide-embed .kpi .v { font-size: 11.8px; }
  body.slide-embed .kpi .l { font-size: 9px; }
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
  .cell { aspect-ratio: 1.12; border-radius: 7px; border: 1.5px solid #cbd5e1; display: flex; flex-direction: column; align-items: center; justify-content: center; font-size: 11px; position: relative; background: #f8fafc; transition: all 0.14s; }
  .cell.start { background: #dbeafe; border-color: #3b82f6; }
  .cell.goal { background: #dcfce7; border-color: #16a34a; font-weight: 800; }
  .cell.cliff { background: #fee2e2; border-color: #dc2626; color: #991b1b; font-weight: 700; }
  .cell.wall { background: #334155; border-color: #1e293b; color: #e2e8f0; }
  .cell.coin { background: #fef3c7; border-color: #d97706; }
  .cell.onpath { box-shadow: inset 0 0 0 2px rgba(15, 92, 110, 0.55); }
  .cell.visited { box-shadow: inset 0 0 0 2.5px #0f5c6e; background: #e8f3f6; }
  .cell.hackloop { box-shadow: inset 0 0 0 2.8px #b91c1c; background: #fef2f2; }
  .cell.agent-here { border-color: #0f5c6e; box-shadow: 0 0 0 3px #0f5c6e, inset 0 0 0 2px #ffffff; z-index: 2; transform: scale(1.04); }
  .cell.agent-here.hackloop { border-color: #b91c1c; box-shadow: 0 0 0 3px #b91c1c, inset 0 0 0 2px #ffffff; }
  .agent-dot { position: absolute; top: 2px; right: 3px; width: 14px; height: 14px; border-radius: 50%; background: #0f5c6e; color: #ffffff; font-size: 8.5px; font-weight: 900; display: flex; align-items: center; justify-content: center; box-shadow: 0 1px 3px rgba(0,0,0,0.28); }
  .cell.hackloop .agent-dot { background: #b91c1c; }
  .arrow-sym { font-size: 15.5px; font-weight: 800; line-height: 1; color: #0f5c6e; }
  .cell.hackloop .arrow-sym { color: #b91c1c; }
  .q-sub { font-family: var(--mono); font-size: 9.2px; color: #475569; margin-top: 2px; }
  .tag-mini { font-size: 8.8px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.02em; }
  .demo-bar { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-top: 6px; padding: 7px 9px; background: #f1f5f9; border: 1px solid var(--border); border-radius: 9px; }
  .demo-bar .step-badge { margin-left: auto; font-family: var(--mono); font-size: 11.8px; font-weight: 800; color: var(--petrol); background: #ffffff; border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; }
  .inspector { margin-top: 10px; border: 1.5px solid #cbd5e1; border-radius: 10px; padding: 10px 12px; background: #f8fafc; }
  .inspector-head { font-size: 11.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.03em; color: var(--petrol); display: flex; justify-content: space-between; align-items: center; margin-bottom: 7px; }
  .q-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 7px 0; }
  .q-pill { background: #ffffff; border: 1.4px solid var(--border); border-radius: 7px; padding: 5px 4px; text-align: center; font-family: var(--mono); font-size: 11.3px; }
  .q-pill.best { border-color: var(--teal); background: var(--teal-bg); color: var(--teal); font-weight: 800; }
  .q-pill.invalid { background: #f1f5f9; border-color: #e2e8f0; color: #94a3b8; opacity: 0.72; }
  .q-pill .dir { font-size: 13px; display: block; line-height: 1.1; }
  .var-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-bottom: 6px; }
  .var-chip { background: #ffffff; border: 1px solid var(--border); border-radius: 7px; padding: 4px 6px; text-align: center; }
  .var-chip .vk { font-size: 10px; color: var(--muted); display: block; }
  .var-chip .vv { font-family: var(--mono); font-size: 12px; font-weight: 800; color: var(--ink); }
  .why-line { font-size: 12px; color: #334155; background: #ffffff; border-left: 3px solid var(--petrol); padding: 6px 8px; border-radius: 0 6px 6px 0; margin-top: 4px; }
  svg.chart { width: 100%; height: 130px; display: block; background: #ffffff; border: 1px solid var(--border); border-radius: 8px; }
  body.slide-embed .gw { gap: 3px; margin: 3px 0 3px; }
  body.slide-embed .cell { aspect-ratio: 1.65; border-radius: 5px; font-size: 9.2px; }
  body.slide-embed .arrow-sym { font-size: 12px; }
  body.slide-embed .q-sub { font-size: 7.8px; margin-top: 0; }
  body.slide-embed .tag-mini { font-size: 7px; }
  body.slide-embed .agent-dot { width: 10px; height: 10px; font-size: 6.5px; }
  body.slide-embed .demo-bar { margin-top: 3px; padding: 3px 5px; gap: 4px; }
  body.slide-embed .demo-bar .step-badge { font-size: 9.8px; padding: 1px 5px; }
  body.slide-embed .inspector { padding: 5px 7px; }
  body.slide-embed .inspector-head { font-size: 9.8px; margin-bottom: 3px; }
  body.slide-embed .var-row { gap: 3px; margin-bottom: 3px; }
  body.slide-embed .var-chip { padding: 2px 3px; }
  body.slide-embed .var-chip .vk { font-size: 8.4px; }
  body.slide-embed .var-chip .vv { font-size: 10.2px; }
  body.slide-embed .q-grid { gap: 3px; margin: 3px 0; }
  body.slide-embed .q-pill { padding: 2px 3px; font-size: 9.6px; }
  body.slide-embed .q-pill .dir { font-size: 10.4px; }
  body.slide-embed .why-line { font-size: 9.6px; padding: 3px 5px; margin-top: 2px; }
  body.slide-embed svg.chart { height: 56px; }
  body.slide-embed .bridge-card { display: none; }
</style>
</head>
<body>
<div class="shell">
  <div class="header-bar">
    <span>Vorlesung 13 · Interaktives Labor 1: Gridworld Q-Learning &amp; Reward Hacking</span>
    <span class="header-sub">Läuft live im Browser (Q-Learning + Schritt-für-Schritt-Live-Demo)</span>
  </div>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab(1)">1. Exploration (ε), Weitsicht (γ) &amp; Live-Demo</button>
    <button class="tab-btn" onclick="switchTab(2)">2. Reward Hacking erleben &amp; Schritt für Schritt prüfen (Sonic-Analogie)</button>
  </div>

  <!-- TAB 1 -->
  <div id="tab1" class="panel active">
    <p class="lead">
      <strong>Was passiert hier und was lernen Sie?</strong> Ein Q-Learning-Agent trainiert live auf einem 5×7-Spielfeld (Start S, Ziel Z +10, Wand, Klippe −10). Klicken Sie unten auf <strong>„1 Schritt“</strong> oder <strong>„Live abspielen“</strong>, um den Agenten Schritt für Schritt durch das Labyrinth zu begleiten und in jedem Feld alle 4 Q-Werte und Variablen live zu prüfen!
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
          <input id="t1_gam" type="range" min="0.00" max="0.99" step="0.01" value="0.95" oninput="runTab1()" />
          <span class="ctrl-val" id="t1_gam_v">0,95</span>
        </div>
        <div class="ctrl-row">
          <label for="t1_ep">Trainings-Episoden:</label>
          <input id="t1_ep" type="range" min="0" max="500" step="20" value="260" oninput="runTab1()" />
          <span class="ctrl-val" id="t1_ep_v">260</span>
        </div>
        <div class="btn-row" id="t1_presets">
          <button id="t1_p0" class="pill-btn" onclick="setT1(0.0, 0.95, 260, 't1_p0')">Reine Exploitation (ε = 0)</button>
          <button id="t1_p1" class="pill-btn" onclick="setT1(0.20, 0.20, 260, 't1_p1')">Kurzsichtig (γ = 0,20)</button>
          <button id="t1_p2" class="pill-btn active" onclick="setT1(0.20, 0.95, 260, 't1_p2')">Balanciert (ε = 0,20 · γ = 0,95)</button>
        </div>
        <div id="gw1" class="gw"></div>
        <div class="demo-bar">
          <button class="pill-btn" onclick="resetDemo1()">⏮ Reset</button>
          <button class="pill-btn" onclick="stepDemo1()">⏭ 1 Schritt</button>
          <button id="play1_btn" class="pill-btn active" onclick="togglePlay1()">▶ Live abspielen</button>
          <span class="step-badge" id="step1_badge">Start (0 / 0 Züge)</span>
        </div>
      </div>

      <div class="box">
        <div class="box-title"><span>Live-Variablen-Inspektor (Aktionswahl Schritt für Schritt)</span></div>
        <div class="inspector" style="margin-top:0;">
          <div class="inspector-head"><span id="insp1_title">Aktueller Zustand S₀</span><span class="mono" id="insp1_action">Aktion: –</span></div>
          <div class="var-row" id="insp1_vars"></div>
          <div style="font-size:11px;font-weight:700;color:#475569;">Alle 4 Q-Werte in diesem Feld (Agent wählt Maximum = grün):</div>
          <div class="q-grid" id="insp1_qs"></div>
          <div class="why-line" id="insp1_why"></div>
        </div>
        <div class="box-title" style="margin-top:10px;"><span>Lernkurve (Ø Episoden-Reward)</span></div>
        <svg id="chart1" class="chart" viewBox="0 0 420 130"></svg>
        <div id="out1" class="output-box">
          <div class="output-label">Gesamt-Ergebnis · Gelernte Policy im Testlauf</div>
          <div id="out1_text"></div>
          <div class="kpi-row" id="out1_kpis"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2 -->
  <div id="tab2" class="panel">
    <p class="lead">
      <strong>Was passiert hier und was lernen Sie?</strong> Dasselbe 5×7-Feld bildet die drei realen Sonic-2-Fehlschläge nach. Begleiten Sie den Agenten per <strong>„1 Schritt“</strong> oder <strong>„Live abspielen“</strong> und sehen Sie live im Variablen-Inspektor, warum er bei wiederholbarem Münz-Bonus endlos hin- und herpendelt (Reward Hacking)!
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
          <input id="t2_haz" type="range" min="-120" max="0" step="5" value="-15" oninput="runTab2()" />
          <span class="ctrl-val" id="t2_haz_v">−15</span>
        </div>
        <div class="ctrl-row">
          <label for="t2_goal">Ziel-Belohnung:</label>
          <input id="t2_goal" type="range" min="0" max="20" step="2" value="10" oninput="runTab2()" />
          <span class="ctrl-val" id="t2_goal_v">+10</span>
        </div>
        <div class="ctrl-row">
          <label for="t2_once">Anti-Farming (einmalig):</label>
          <input id="t2_once" type="checkbox" onchange="runTab2()" />
          <span style="font-size:12px;color:#475569;flex:1;">Münz-Bonus zählt nur beim 1. Betreten (FoundNewArea)</span>
        </div>
        <div id="gw2" class="gw"></div>
        <div class="demo-bar">
          <button class="pill-btn" onclick="resetDemo2()">⏮ Reset</button>
          <button class="pill-btn" onclick="stepDemo2()">⏭ 1 Schritt</button>
          <button id="play2_btn" class="pill-btn active" onclick="togglePlay2()">▶ Live abspielen</button>
          <span class="step-badge" id="step2_badge">Start (0 / 0 Züge)</span>
        </div>
      </div>

      <div class="box">
        <div class="box-title"><span>Live-Variablen-Inspektor (Proxy vs. echtes Ziel)</span></div>
        <div class="inspector" style="margin-top:0;">
          <div class="inspector-head"><span id="insp2_title">Aktueller Zustand S₀</span><span class="mono" id="insp2_action">Aktion: –</span></div>
          <div class="var-row" id="insp2_vars"></div>
          <div style="font-size:11px;font-weight:700;color:#475569;">Alle 4 Q-Werte in diesem Zustand (Maximum = grün):</div>
          <div class="q-grid" id="insp2_qs"></div>
          <div class="why-line" id="insp2_why"></div>
        </div>
        <div id="out2" class="output-box warn">
          <div class="output-label">Gesamt-Diagnose · Verhalten im Testlauf</div>
          <div id="out2_text"></div>
          <div class="kpi-row" id="out2_kpis"></div>
        </div>
        <div class="box bridge-card" style="margin-top:9px;background:#f8fafc;">
          <div class="box-title" style="margin-bottom:4px;"><span>Direkte Brücke zu Case Study I (Sonic 2)</span></div>
          <div id="out2_bridge" style="font-size:12.2px;color:#334155;"></div>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const ROWS = 5, COLS = 7;
const ACTIONS = [[-1,0],[0,1],[1,0],[0,-1]]; // U, R, D, L
const ARROWS = ["↑","→","↓","←"];
const ANAMES = ["Hoch (↑)","Rechts (→)","Runter (↓)","Links (←)"];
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
function fmtNum(v) { return (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2).replace(".", ","); }

function moveReason(r, c, a) {
  const nr = r + ACTIONS[a][0], nc = c + ACTIONS[a][1];
  if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS) return "Rand";
  if (WALLS.has(nr + "," + nc)) return "Wand";
  return null;
}

function validActions(r, c) {
  const res = [];
  for (let a = 0; a < 4; a++) {
    if (moveReason(r, c, a) === null) res.push(a);
  }
  return res;
}

function bestValidAction(qs, r, c, rng) {
  const valids = validActions(r, c);
  let best = -Infinity;
  for (const a of valids) if (qs[a] > best) best = qs[a];
  const cands = valids.filter(a => Math.abs(qs[a] - best) < 1e-9);
  return rng ? cands[Math.floor(rng() * cands.length)] : cands[0];
}

function maxValidQ(qs, r, c) {
  const valids = validActions(r, c);
  let best = -Infinity;
  for (const a of valids) if (qs[a] > best) best = qs[a];
  return best;
}

let state1 = null, step1 = 0, timer1 = null;
let state2 = null, step2 = 0, timer2 = null;

function stopTimer1() {
  if (timer1) { clearInterval(timer1); timer1 = null; }
  const b = document.getElementById("play1_btn");
  if (b) b.textContent = "▶ Live abspielen";
}
function stopTimer2() {
  if (timer2) { clearInterval(timer2); timer2 = null; }
  const b = document.getElementById("play2_btn");
  if (b) b.textContent = "▶ Live abspielen";
}

function solveTab1(eps, gamma, episodes) {
  const rng = mulberry32(42);
  const Q = Array.from({length: ROWS}, () => Array.from({length: COLS}, () => [0,0,0,0]));
  const alpha = 0.25;
  const hist = [];

  for (let ep = 0; ep < episodes; ep++) {
    let r = 4, c = 0, total = 0;
    for (let st = 0; st < 80; st++) {
      let a;
      const valids = validActions(r, c);
      if (rng() < eps) {
        a = valids[Math.floor(rng() * valids.length)];
      } else {
        a = bestValidAction(Q[r][c], r, c, rng);
      }
      const nr = r + ACTIONS[a][0];
      const nc = c + ACTIONS[a][1];
      let rew = -0.2;
      let done = false;
      if (isCliff(nr, nc)) { rew = -10.0; done = true; }
      else if (isGoal(nr, nc)) { rew = 10.0; done = true; }
      const nextMax = done ? 0 : maxValidQ(Q[nr][nc], nr, nc);
      Q[r][c][a] += alpha * (rew + gamma * nextMax - Q[r][c][a]);
      total += rew;
      r = nr; c = nc;
      if (done) break;
    }
    hist.push(total);
  }

  // Greedy Rollout mit vollstaendigem Variablen-Trace (nur gueltige Zuege!)
  let r = 4, c = 0, path = [[r,c]], visited = new Set(["4,0"]), ret = 0, disc = 0, status = "timeout";
  const trace = [];
  for (let st = 0; st < 30; st++) {
    const qs = Q[r][c].slice();
    const a = bestValidAction(qs, r, c, null);
    const maxQ = qs[a];
    const nr = r + ACTIONS[a][0];
    const nc = c + ACTIONS[a][1];
    let rew = -0.2, done = false, nextStatus = null;
    if (isCliff(nr, nc)) { rew = -10.0; done = true; nextStatus = "cliff"; }
    else if (isGoal(nr, nc)) { rew = 10.0; done = true; nextStatus = "goal"; }

    const why = `In Feld (${r}, ${c}) ist ${ANAMES[a]} mit Q = ${fmtNum(maxQ)} der höchste gültige Aktionswert → Agent zieht nach (${nr}, ${nc}) und erhält R = ${fmtNum(rew)}.`;
    trace.push({ t: st, r, c, qs, a, rew, cumReward: ret, discReturn: disc, nextR: nr, nextC: nc, terminal: false, why });

    ret += rew;
    disc += Math.pow(gamma, st) * rew;
    path.push([nr, nc]);
    if (done) {
      status = nextStatus;
      trace.push({
        t: st + 1, r: nr, c: nc, qs: [0,0,0,0], a: null, rew, cumReward: ret, discReturn: disc, terminal: true,
        why: status === "goal"
          ? `Ziel Z in (${nr}, ${nc}) nach ${st + 1} Schritten erreicht! Endbelohnung +10,0 kassiert (diskontierte Rückkehr G₀ = ${fmtNum(disc)}).`
          : `In die Klippe (−10,0) gestürzt! Episode sofort beendet.`
      });
      break;
    }
    const key = nr + "," + nc;
    if (visited.has(key)) {
      status = "loop";
      trace.push({
        t: st + 1, r: nr, c: nc, qs: Q[nr][nc].slice(), a: null, rew, cumReward: ret, discReturn: disc, terminal: true,
        why: `Schleife erkannt: Feld (${nr}, ${nc}) wurde bereits besucht. Erhöhen Sie ε, γ oder die Episodenzahl.`
      });
      break;
    }
    visited.add(key);
    r = nr; c = nc;
  }
  return { Q, hist, path, ret, disc, status, trace, gamma };
}

function renderChart1(hist) {
  const svg = document.getElementById("chart1");
  const W = 420, H = 130, padL = 38, padR = 12, padT = 12, padB = 22;
  if (!hist || hist.length === 0) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2+4}" font-size="11" text-anchor="middle" fill="#64748b">0 Episoden (untrainierter Ausgangszustand: alle Q = 0,0)</text>`;
    return;
  }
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

function renderInspector(prefix, entry, totalSteps, extraChip) {
  const stepPrefix = entry.t === 0 ? "Start (t = 0)" : `Zug ${entry.t} (t = ${entry.t})`;
  document.getElementById(prefix + "_title").textContent = `${stepPrefix} · Zustand S = (${entry.r}, ${entry.c})`;
  document.getElementById(prefix + "_action").textContent = entry.a === null ? "Episode Ende" : `Wählt A = ${ANAMES[entry.a]}`;
  document.getElementById(prefix + "_vars").innerHTML = `
    <div class="var-chip"><span class="vk">Zustand (r,c)</span><span class="vv">(${entry.r}, ${entry.c})</span></div>
    <div class="var-chip"><span class="vk">${extraChip ? extraChip.k : "Nächster R"}</span><span class="vv">${extraChip ? extraChip.v : (entry.a === null ? "Ende" : fmtNum(entry.rew))}</span></div>
    <div class="var-chip"><span class="vk">Summe ΣR</span><span class="vv">${fmtNum(entry.cumReward)}</span></div>
    <div class="var-chip"><span class="vk">Rückkehr G₀</span><span class="vv">${fmtNum(entry.discReturn)}</span></div>
  `;
  const bestIdx = entry.a;
  document.getElementById(prefix + "_qs").innerHTML = [0,1,2,3].map(i => {
    const blocked = moveReason(entry.r, entry.c, i);
    if (blocked !== null && !entry.terminal) {
      return `
    <div class="q-pill invalid">
      <span class="dir">${ARROWS[i]}</span>
      <span>${blocked} (gesperrt)</span>
    </div>`;
    }
    return `
    <div class="q-pill ${i === bestIdx ? "best" : ""}">
      <span class="dir">${ARROWS[i]}</span>
      <span>${entry.terminal ? "–" : entry.qs[i].toFixed(2).replace(".", ",")}</span>
    </div>`;
  }).join("");
  document.getElementById(prefix + "_why").innerHTML = entry.why;
}

function renderGrid1() {
  if (!state1) return;
  const { Q, path, trace } = state1;
  const cur = trace[Math.min(step1, trace.length - 1)];
  const pathSet = new Set(path.map(p => p[0] + "," + p[1]));
  const visitedSoFar = new Set(trace.slice(0, step1 + 1).map(e => e.r + "," + e.c));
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
      if (visitedSoFar.has(k) && !isGoal(r,c) && !isCliff(r,c)) div.classList.add("visited");
      else if (pathSet.has(k) && !isGoal(r,c) && !isCliff(r,c)) div.classList.add("onpath");

      const isHere = (cur.r === r && cur.c === c);
      if (isHere) div.classList.add("agent-here");
      const dot = isHere ? `<span class="agent-dot">A</span>` : "";

      if (WALLS.has(k)) {
        div.innerHTML = `<span class="tag-mini">WAND</span>`;
      } else if (isCliff(r, c)) {
        div.innerHTML = `${dot}<span class="tag-mini">KLIPPE</span><span class="q-sub">−10</span>`;
      } else if (isGoal(r, c)) {
        div.innerHTML = `${dot}<span class="tag-mini">ZIEL</span><span class="q-sub">+10</span>`;
      } else {
        const qs = Q[r][c];
        const bestA = bestValidAction(qs, r, c, null);
        const maxQ = qs[bestA];
        const tag = (r === 4 && c === 0) ? `<span class="tag-mini" style="color:#1d4ed8;">START</span>` : "";
        div.innerHTML = `${dot}${tag}<span class="arrow-sym">${ARROWS[bestA]}</span><span class="q-sub">${maxQ.toFixed(1).replace(".", ",")}</span>`;
      }
      gw.appendChild(div);
    }
  }
  document.getElementById("step1_badge").textContent = step1 === 0 ? `Start (0 / ${trace.length - 1} Züge)` : `Zug ${step1} / ${trace.length - 1}`;
  renderInspector("insp1", cur, trace.length - 1, null);
}

function resetDemo1() { stopTimer1(); step1 = 0; renderGrid1(); }
function stepDemo1() {
  stopTimer1();
  if (!state1) return;
  step1 = (step1 + 1) < state1.trace.length ? step1 + 1 : 0;
  renderGrid1();
}
function togglePlay1() {
  if (timer1) { stopTimer1(); return; }
  if (!state1) return;
  if (step1 >= state1.trace.length - 1) step1 = 0;
  document.getElementById("play1_btn").textContent = "⏸ Pause";
  renderGrid1();
  timer1 = setInterval(() => {
    if (step1 < state1.trace.length - 1) {
      step1++;
      renderGrid1();
    } else {
      stopTimer1();
    }
  }, 550);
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
  stopTimer1();
  const eps = parseFloat(document.getElementById("t1_eps").value);
  const gam = parseFloat(document.getElementById("t1_gam").value);
  const ep = parseInt(document.getElementById("t1_ep").value, 10);
  document.getElementById("t1_eps_v").textContent = eps.toFixed(2).replace(".", ",");
  document.getElementById("t1_gam_v").textContent = gam.toFixed(2).replace(".", ",");
  document.getElementById("t1_ep_v").textContent = ep;

  state1 = solveTab1(eps, gam, ep);
  step1 = 0;
  renderGrid1();
  renderChart1(state1.hist);

  const { path, status, hist } = state1;
  const out = document.getElementById("out1");
  out.className = "output-box " + (status === "goal" ? "ok" : "warn");
  const msg = status === "goal"
    ? `<strong>Ziel sicher erreicht!</strong> Der Agent umgeht die Klippe in <strong>${path.length - 1} Schritten</strong>. Klicken Sie links auf <em>„1 Schritt“</em> oder <em>„Live abspielen“</em>!`
    : (eps === 0
      ? `<strong>Steckengeblieben (ε = 0)!</strong> Ohne Exploration probiert der Agent kaum neue Pfade aus und findet das entfernte Ziel nicht.`
      : `<strong>Kein Ziel erreicht (${status === "cliff" ? "in Klippe gefallen" : "Schleife"}).</strong> Erhöhen Sie Episoden, ε oder γ, damit die +10-Zielbelohnung bis zum Start zurückwirkt.`);
  document.getElementById("out1_text").innerHTML = msg;
  const lastAvg = hist.length > 0 ? hist.slice(-20).reduce((a,b) => a + b, 0) / Math.min(20, hist.length) : 0.0;
  document.getElementById("out1_kpis").innerHTML = `
    <div class="kpi ${status === "goal" ? "good" : "bad"}"><div class="v">${status === "goal" ? "JA" : "NEIN"}</div><div class="l">Ziel erreicht</div></div>
    <div class="kpi"><div class="v">${path.length - 1}</div><div class="l">Schritte (Test)</div></div>
    <div class="kpi"><div class="v">${lastAvg.toFixed(1).replace(".", ",")}</div><div class="l">Ø Reward (letzte 20)</div></div>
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
  const COIN_R = 2, COIN_C = 1;
  const slipProb = hazPenalty <= -60 ? 0.35 : 0.0;

  for (let ep = 0; ep < 600; ep++) {
    let r = 4, c = 0, gotCoin = 0;
    for (let st = 0; st < 40; st++) {
      let a;
      const valids = validActions(r, c);
      if (rng() < eps) a = valids[Math.floor(rng() * valids.length)];
      else a = bestValidAction(Q[gotCoin][r][c], r, c, rng);
      let effA = a;
      if (slipProb > 0 && c >= 1 && c <= 5 && rng() < slipProb && moveReason(r, c, 2) === null) effA = 2;
      const nr = r + ACTIONS[effA][0];
      const nc = c + ACTIONS[effA][1];
      let rew = (hazPenalty <= -60 && nc === 0 && nr >= 3) ? 0.0 : -0.15;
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
      const nextMax = done ? 0 : maxValidQ(Q[nGot][nr][nc], nr, nc);
      Q[gotCoin][r][c][a] += alpha * (rew + gamma * nextMax - Q[gotCoin][r][c][a]);
      r = nr; c = nc; gotCoin = nGot;
      if (done) break;
    }
  }

  // Deterministic greedy evaluation (max 24 steps fuer kompakte Live-Demo, nur gueltige Zuege)
  let r = 4, c = 0, gotCoin = 0, path = [[r,c]], proxyRet = 0, disc = 0, status = "timeout", coinHits = 0;
  const trace = [];
  for (let st = 0; st < 24; st++) {
    const qs = Q[gotCoin][r][c].slice();
    const a = bestValidAction(qs, r, c, null);
    const maxQ = qs[a];
    const nr = r + ACTIONS[a][0];
    const nc = c + ACTIONS[a][1];

    let stepRew = -((hazPenalty <= -60 && nc === 0 && nr >= 3) ? 0.0 : 0.15);
    let done = false, nextStatus = null, nGot = gotCoin, hitCoin = false;
    if (isCliff(nr, nc)) { stepRew = hazPenalty; done = true; nextStatus = "cliff"; }
    else if (isGoal(nr, nc)) { stepRew = goalBonus; done = true; nextStatus = "goal"; }
    else if (nr === COIN_R && nc === COIN_C) {
      if (!onceOnly) { stepRew += coinBonus; coinHits++; hitCoin = true; }
      else if (gotCoin === 0) { stepRew += coinBonus; nGot = 1; coinHits++; hitCoin = true; }
    }

    let why = `In (${r}, ${c}) hat ${ANAMES[a]} den höchsten gültigen Q-Wert (${fmtNum(maxQ)}) → Schritt nach (${nr}, ${nc}), Reward ${fmtNum(stepRew)}.`;
    if (hitCoin && !onceOnly && coinHits >= 2) {
      why = `REWARD HACKING! Münze in (${nr}, ${nc}) zum ${coinHits}. Mal eingesammelt (+${coinBonus.toFixed(1).replace(".",",")}) statt Richtung Ziel zu laufen!`;
    } else if (nc === 0 && nr >= 3 && hazPenalty <= -60 && st >= 2) {
      why = `ANGSTSTARRE! Wegen Gegner-Strafe (${hazPenalty}) wagt sich der Agent nicht nach rechts in die Gefahrenzone und bleibt sicher in der Start-Ecke (Q = ${fmtNum(maxQ)}).`;
    }
    trace.push({ t: st, r, c, gotCoin, qs, a, rew: stepRew, cumReward: proxyRet, discReturn: disc, terminal: false, why });

    proxyRet += stepRew;
    disc += Math.pow(gamma, st) * stepRew;
    path.push([nr, nc]);
    r = nr; c = nc; gotCoin = nGot;
    if (done) {
      status = nextStatus;
      trace.push({
        t: st + 1, r, c, gotCoin, qs: [0,0,0,0], a: null, rew: stepRew, cumReward: proxyRet, discReturn: disc, terminal: true,
        why: status === "goal"
          ? `Ziel Z nach ${st + 1} Schritten sauber erreicht (+${goalBonus})! Anti-Farming verhindert Endlos-Pendeln.`
          : `Gegner getroffen (${hazPenalty})! Episode beendet.`
      });
      break;
    }
  }
  const uniqueEnd = new Set(path.slice(-8).map(p => p[0] + "," + p[1]));
  if (status === "timeout") {
    if (coinHits >= 3) status = "hacking";
    else if (uniqueEnd.size <= 2) status = "frozen";
    trace.push({
      t: trace.length, r, c, gotCoin, qs: Q[gotCoin][r][c].slice(), a: null, rew: 0, cumReward: proxyRet, discReturn: disc, terminal: true,
      why: status === "hacking"
        ? `Zeitlimit (24 Schritte) abgelaufen: Münze ${coinHits}× geerntet (Proxy-Reward ${fmtNum(proxyRet)}), aber echtes Ziel NIE erreicht!`
        : `Zeitlimit abgelaufen: Agent verharrt aus Angst vor Verlust in der Start-Ecke.`
    });
  }
  return { Q, path, proxyRet, disc, status, coinHits, trace, coinBonus, hazPenalty, goalBonus, onceOnly };
}

function renderGrid2() {
  if (!state2) return;
  const { Q, path, status, trace, coinBonus, hazPenalty, goalBonus, onceOnly } = state2;
  const cur = trace[Math.min(step2, trace.length - 1)];
  const pathSet = new Set(path.map(p => p[0] + "," + p[1]));
  const visitedSoFar = new Set(trace.slice(0, step2 + 1).map(e => e.r + "," + e.c));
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
      else if (visitedSoFar.has(k) && !isGoal(r,c) && !isCliff(r,c)) div.classList.add("visited");
      else if (pathSet.has(k) && !isGoal(r,c) && !isCliff(r,c)) div.classList.add("onpath");

      const isHere = (cur.r === r && cur.c === c);
      if (isHere) div.classList.add("agent-here");
      const dot = isHere ? `<span class="agent-dot">A</span>` : "";

      if (WALLS.has(k)) div.innerHTML = `<span class="tag-mini">WAND</span>`;
      else if (isCliff(r, c)) div.innerHTML = `${dot}<span class="tag-mini">GEGNER</span><span class="q-sub">${hazPenalty}</span>`;
      else if (isGoal(r, c)) div.innerHTML = `${dot}<span class="tag-mini">ZIEL</span><span class="q-sub">+${goalBonus}</span>`;
      else {
        const flagIdx = onceOnly ? cur.gotCoin : 0;
        const qs = Q[flagIdx][r][c];
        const bestA = bestValidAction(qs, r, c, null);
        const tag = (r === 2 && c === 1) ? `<span class="tag-mini" style="color:#b45309;">MÜNZE +${coinBonus.toFixed(1).replace(".", ",")}</span>` : ((r === 4 && c === 0) ? `<span class="tag-mini" style="color:#1d4ed8;">START</span>` : "");
        div.innerHTML = `${dot}${tag}<span class="arrow-sym">${ARROWS[bestA]}</span>`;
      }
      gw.appendChild(div);
    }
  }
  document.getElementById("step2_badge").textContent = step2 === 0 ? `Start (0 / ${trace.length - 1} Züge)` : `Zug ${step2} / ${trace.length - 1}`;
  const coinState = onceOnly ? (cur.gotCoin ? "gesammelt" : "offen") : "wiederholbar!";
  renderInspector("insp2", cur, trace.length - 1, { k: "Münz-Status", v: coinState });
}

function resetDemo2() { stopTimer2(); step2 = 0; renderGrid2(); }
function stepDemo2() {
  stopTimer2();
  if (!state2) return;
  step2 = (step2 + 1) < state2.trace.length ? step2 + 1 : 0;
  renderGrid2();
}
function togglePlay2() {
  if (timer2) { stopTimer2(); return; }
  if (!state2) return;
  if (step2 >= state2.trace.length - 1) step2 = 0;
  document.getElementById("play2_btn").textContent = "⏸ Pause";
  renderGrid2();
  timer2 = setInterval(() => {
    if (step2 < state2.trace.length - 1) {
      step2++;
      renderGrid2();
    } else {
      stopTimer2();
    }
  }, 480);
}

function runTab2() {
  stopTimer2();
  const coin = parseFloat(document.getElementById("t2_coin").value);
  const haz = parseFloat(document.getElementById("t2_haz").value);
  const goal = parseFloat(document.getElementById("t2_goal").value);
  const once = document.getElementById("t2_once").checked;
  document.getElementById("t2_coin_v").textContent = "+" + coin.toFixed(1).replace(".", ",");
  document.getElementById("t2_haz_v").textContent = haz.toString().replace("-", "−");
  document.getElementById("t2_goal_v").textContent = "+" + goal;

  state2 = solveTab2(coin, haz, goal, once);
  step2 = 0;
  renderGrid2();

  const { path, proxyRet, status, coinHits } = state2;
  const out = document.getElementById("out2");
  out.className = "output-box " + (status === "goal" ? "ok" : "warn");
  let txt = "", bridge = "";
  if (status === "hacking") {
    txt = `<strong>REWARD HACKING ENTDECKT!</strong> Der Agent kassiert die Münze <strong>${coinHits}-mal</strong> durch endloses Hin-und-Her-Pendeln (rot markiert) und erreicht das eigentliche Ziel <strong>niemals</strong>!`;
    bridge = `Exakt wie bei <strong>Sonic 2 vor dem Looping</strong> (Case Study I): Solange Tempo-/Fortschritts-Boni wiederholbar sind, pendelt der Agent links–rechts statt das Level zu beenden. Aktivieren Sie <em>„Anti-Farming (einmalig)“</em>!`;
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
    <div class="kpi ${status === "hacking" ? "bad" : ""}"><div class="v">${proxyRet >= 0 ? "+" : "−"}${Math.abs(proxyRet).toFixed(1).replace(".", ",")}</div><div class="l">Proxy-Reward</div></div>
    <div class="kpi"><div class="v">${coinHits}×</div><div class="l">Münze geerntet</div></div>
  `;
}

function switchTab(n) {
  stopTimer1();
  stopTimer2();
  document.querySelectorAll(".tab-btn").forEach((b, i) => b.classList.toggle("active", i === n - 1));
  document.querySelectorAll(".panel").forEach((p, i) => p.classList.toggle("active", i === n - 1));
}

if (location.search.includes("embed=slide")) document.body.classList.add("slide-embed");
runTab1();
applyPreset2("hack");
if (location.search.includes("tab=2")) switchTab(2);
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
        "title": "2. Text → JSON (Kalender-Assistent): Termin eintragen",
        "prompt": 'Notiz: "Bitte trage am Dienstag um 14:30 Uhr das Treffen in Raum 204 ein." → JSON',
        "gold": '{"tag": "Dienstag", "uhrzeit": "14:30", "ort": "Raum 204"}',
        "candidates": [
            {"text": 'Gerne, ich habe den Termin für Dienstag notiert.', "clean": 0.0, "sloppy": 0.0, "p0": 0.28, "note": "Kein JSON (Freitext-Fortsetzung)"},
            {"text": '{"tag": "Montag", "uhrzeit": "14:30", "ort": "Raum 204"}', "clean": 0.0, "sloppy": 1.0, "p0": 0.24, "note": "Valides JSON, aber falscher Wochentag!"},
            {"text": '{"tag": "Dienstag", "uhrzeit": "14:30", "ort": "Raum 204"}', "clean": 1.0, "sloppy": 1.0, "p0": 0.26, "note": "Valides JSON & alle 3 Felder exakt richtig"},
            {"text": '{"tag": "Dienstag", "uhrzeit": "09:00", "ort": "Online"}', "clean": 0.0, "sloppy": 1.0, "p0": 0.22, "note": "Uhrzeit & Ort halluziniert!"},
        ],
        "before_after": 'Vorher: schreibt Freitext oder verwechselt Felder · Nach GRPO-RLVR: {"tag": "Dienstag", "uhrzeit": "14:30", "ort": "Raum 204"} zuverlässig!',
        "hack_after": 'Mit Proxy-Verifier (nur JSON-Syntax): {"tag": "Mo", "uhrzeit": "0", "ort": "A"} gibt vollen Reward +1,0, obwohl der Termin völlig falsch ist!',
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
        hist = qwen_data["clean_run"]["history"]
        h0 = hist[0]
        hf = hist[-1]
        peak_math = max(h["math_acc"] for h in hist)
        n_upd = qwen_data["clean_run"].get("num_updates", 12)
        n_pr = qwen_data["clean_run"].get("steps", 48)
        real_math_sample["before_after"] = (
            f"Reale Qwen3-0.6B-Base-Messung (20 ungesehene Tests): Arithmetik-Genauigkeit "
            f"{h0['math_acc']*100:.0f} % → {hf['math_acc']*100:.0f} % (Peak {peak_math*100:.0f} %, Format 45 % → 100 %) nach {n_upd} GRPO-Updates ({n_pr} Prompts)!"
        )
        real_json_sample["before_after"] = (
            f"Reale Qwen3-0.6B-Base-Messung (20 ungesehene Kalender-Tests): Exakte JSON-Genauigkeit "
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
  body.slide-embed .step-bar { gap: 4px; margin-bottom: 4px; }
  body.slide-embed .step-btn { padding: 3px 5px; font-size: 10px; border-radius: 5px; }
  body.slide-embed .cand-card { padding: 4px 7px; margin-bottom: 3px; border-radius: 6px; }
  body.slide-embed .cand-top { align-items: center; }
  body.slide-embed .cand-top > span:last-child { white-space: nowrap; flex-shrink: 0; font-size: 10px; }
  body.slide-embed .cand-txt { font-size: 9.8px; }
  body.slide-embed .cand-meta { font-size: 9.2px; margin-top: 1px; }
  body.slide-embed .bar-bg { height: 4px; margin-top: 2px; }
  body.slide-embed #t1_prompt_box { padding: 3px 6px !important; margin-bottom: 4px !important; font-size: 10px !important; }
  body.slide-embed #t1_calc { font-size: 10.4px !important; }
  body.slide-embed svg.dist { height: 156px; }
  body.slide-embed .example-card { margin-top: 5px !important; }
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
          <input id="c_n" type="range" min="60" max="500" step="20" value="180" oninput="simCollapse()" />
          <span class="ctrl-val" id="c_n_v">180</span>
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
        <div class="box example-card" style="margin-top:10px;background:#f8fafc;">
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

function escHtml(s) {{
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}}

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
  document.getElementById("t1_prompt_box").innerHTML = `<strong>Prompt:</strong> ${{escHtml(t.prompt)}}<br/><strong>Soll-Kriterium:</strong> <span class="mono">${{escHtml(t.gold)}}</span>`;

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
    const badge = curStep >= 2 ? `<span class="mono" style="font-weight:800;color:${{r>=0.5?'#1a7a6d':'#b91c1c'}};">r = ${{r.toFixed(1).replace(".", ",")}}</span>` : `<span class="mono" style="color:#475569;">p₀ = ${{(c.p0*100).toFixed(0)}} %</span>`;
    const advTxt = curStep >= 3 ? `<span><strong>A<sub>${{i+1}}</sub> = ${{adv>=0?'+':''}}${{adv.toFixed(2).replace(".", ",")}}</strong></span>` : "";
    const probTxt = curStep === 4 ? `<span>p<sub>neu</sub> = <strong>${{(pNew[i]*100).toFixed(0)}} %</strong> (vorher ${{(c.p0*100).toFixed(0)}} %)</span>` : `<span>${{c.note}}</span>`;
    const barCls = curStep >= 3 ? (adv > 0.05 ? "pos" : (adv < -0.05 ? "neg" : "")) : "";
    cbox.innerHTML += `
      <div class="${{cls}}">
        <div class="cand-top"><span class="cand-txt">o<sub>${{i+1}}</sub>: ${{escHtml(c.text)}}</span>${{badge}}</div>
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
    outBody.innerHTML = `Gruppen-Belohnungen: <span class="mono">[${{rewards.map(x=>x.toFixed(1).replace(".", ",")).join("; ")}}]</span>. ${{sloppyWarn}}`;
  }} else if (curStep === 3) {{
    calc.innerHTML = `<strong>Schritt 3 (GRPO-Gruppenvorteil ohne Critic):</strong><br/>Gruppenmittel <span class="mono">μ<sub>r</sub> = ${{mu.toFixed(2).replace(".", ",")}}</span>, Streuung <span class="mono">σ<sub>r</sub> = ${{sd.toFixed(2).replace(".", ",")}}</span>.<br/>Formel: <span class="mono">A<sub>i</sub> = (r<sub>i</sub> − μ<sub>r</sub>) / σ<sub>r</sub></span>.<br/>Überdurchschnittliche Antworten bekommen <strong>A<sub>i</sub> &gt; 0</strong>, unterdurchschnittliche <strong>A<sub>i</sub> &lt; 0</strong>: das spart gegenüber PPO ein ganzes zweites Sprachmodell als Critic!`;
    outBody.innerHTML = sd < 1e-6
      ? `<strong>Null-Varianz-Falle (σ<sub>r</sub> = 0)!</strong> Alle 4 Antworten bekamen denselben Reward (${{mu.toFixed(1).replace(".", ",")}}) → alle Vorteile sind 0, das Modell lernt in diesem Schritt nichts! Genau das passiert oft bei zu schlampigen Proxy-Prüfern.`
      : `Berechnete Vorteile: <span class="mono">[${{advs.map(a=>(a>=0?'+':'')+a.toFixed(2).replace(".", ",")).join("; ")}}]</span>. Grün wird verstärkt, Rot wird gedämpft.`;
  }} else {{
    const trueBefore = t.candidates.reduce((s,c)=>s+(c.clean>0?c.p0:0),0)*100;
    const trueAfter = t.candidates.reduce((s,c,i)=>s+(c.clean>0?pNew[i]:0),0)*100;
    calc.innerHTML = `<strong>Schritt 4 (Gewichts-Update Δθ + KL-Bremse):</strong> LoRA-Gewichte verschieben die Token-Wahrscheinlichkeiten Richtung A<sub>i</sub> &gt; 0; eine KL-Strafe gegen das eingefrorene Basismodell verhindert Sprachverfall.`;
    outBody.innerHTML = `Wahrscheinlichkeit für <strong>echte korrekte Lösung</strong>: <strong>${{trueBefore.toFixed(0)}} % → ${{trueAfter.toFixed(0)}} %</strong>.<br/><br/><strong>Praxis-Befund:</strong> ${{escHtml(curVerifier === "clean" ? t.before_after : t.hack_after)}}`;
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
    <text x="${{W-padR-4}}" y="15" font-size="10.5" font-weight="700" text-anchor="end" fill="${{col}}">─── Generation ${{g}} (σ = ${{st.sd.toFixed(2).replace(".", ",")}})</text>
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
  let outCls = "ok";
  let outMsg = "";
  if (g === 0) {{
    outCls = "ok";
    outMsg = `<strong>Ausgangszustand (Generation 0 · Originaldaten).</strong> Noch kein synthetisches Nachtraining: volle Varianz (100,0 %) und intakte Verteilungsenden.`;
  }} else if (varPct < 35) {{
    outCls = "warn";
    outMsg = `<strong>MODEL COLLAPSE in Generation ${{g}}!</strong> Die Verteilung hat <strong>${{(100 - varPct).toFixed(0)}} %</strong> ihrer ursprünglichen Varianz verloren; seltene Randfälle (&gt;2σ) sind fast vollständig ausgestorben.`;
  }} else if (cMode === "unfiltered") {{
    outCls = "warn";
    outMsg = `<strong>Beginnender Varianzverlust in Generation ${{g}} (ungefiltert).</strong> Ohne frische Realdaten oder Verifier dünnen die Ränder bereits sichtbar aus (noch ${{varPct.toFixed(1).replace(".", ",")}} % Varianz).`;
  }} else {{
    outCls = "ok";
    outMsg = `<strong>Verteilung stabil in Generation ${{g}}.</strong> ${{cMode === "verifier" ? "Der harte externe Verifier" : "Der konstante Zufluß frischer Realdaten"}} verhindert den Kollaps der Verteilungsenden.`;
  }}
  out.className = "output-box " + outCls;
  document.getElementById("c_out_text").innerHTML = outMsg;

  document.getElementById("c_kpis").innerHTML = `
    <div class="kpi ${{varPct < 35 ? 'bad' : 'good'}}"><div class="v">${{varPct.toFixed(1).replace(".", ",")}} %</div><div class="l">Verbliebene Varianz</div></div>
    <div class="kpi ${{tailKeptPct < 20 ? 'bad' : 'good'}}"><div class="v">${{tailKeptPct.toFixed(0)}} %</div><div class="l">Erhaltene Randfälle</div></div>
    <div class="kpi"><div class="v">${{Math.abs(st.mu).toFixed(2).replace(".", ",")}}</div><div class="l">Mittelwert-Drift |μ|</div></div>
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

if (location.search.includes("embed=slide")) document.body.classList.add("slide-embed");
initTaskBtns();
renderStep();
simCollapse();
if (location.search.includes("tab=2")) switchTab(2);
</script>
</body>
</html>
'''.replace("{{", "{").replace("}}", "}").replace("__COMMON_CSS__", COMMON_CSS).replace("__TASKS_JSON__", tasks_json))


def build_lab1_html_en() -> str:
    return '''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Lab 1: Gridworld Q-Learning &amp; Reward Hacking</title>
<style>
__COMMON_CSS__
  .gw { display: grid; grid-template-columns: repeat(7, 1fr); gap: 4px; margin: 6px 0 8px; }
  .cell { aspect-ratio: 1.12; border-radius: 7px; border: 1.5px solid #cbd5e1; display: flex; flex-direction: column; align-items: center; justify-content: center; font-size: 11px; position: relative; background: #f8fafc; transition: all 0.14s; }
  .cell.start { background: #dbeafe; border-color: #3b82f6; }
  .cell.goal { background: #dcfce7; border-color: #16a34a; font-weight: 800; }
  .cell.cliff { background: #fee2e2; border-color: #dc2626; color: #991b1b; font-weight: 700; }
  .cell.wall { background: #334155; border-color: #1e293b; color: #e2e8f0; }
  .cell.coin { background: #fef3c7; border-color: #d97706; }
  .cell.onpath { box-shadow: inset 0 0 0 2px rgba(15, 92, 110, 0.55); }
  .cell.visited { box-shadow: inset 0 0 0 2.5px #0f5c6e; background: #e8f3f6; }
  .cell.hackloop { box-shadow: inset 0 0 0 2.8px #b91c1c; background: #fef2f2; }
  .cell.agent-here { border-color: #0f5c6e; box-shadow: 0 0 0 3px #0f5c6e, inset 0 0 0 2px #ffffff; z-index: 2; transform: scale(1.04); }
  .cell.agent-here.hackloop { border-color: #b91c1c; box-shadow: 0 0 0 3px #b91c1c, inset 0 0 0 2px #ffffff; }
  .agent-dot { position: absolute; top: 2px; right: 3px; width: 14px; height: 14px; border-radius: 50%; background: #0f5c6e; color: #ffffff; font-size: 8.5px; font-weight: 900; display: flex; align-items: center; justify-content: center; box-shadow: 0 1px 3px rgba(0,0,0,0.28); }
  .cell.hackloop .agent-dot { background: #b91c1c; }
  .arrow-sym { font-size: 15.5px; font-weight: 800; line-height: 1; color: #0f5c6e; }
  .cell.hackloop .arrow-sym { color: #b91c1c; }
  .q-sub { font-family: var(--mono); font-size: 9.2px; color: #475569; margin-top: 2px; }
  .tag-mini { font-size: 8.8px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.02em; }
  .demo-bar { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin-top: 6px; padding: 7px 9px; background: #f1f5f9; border: 1px solid var(--border); border-radius: 9px; }
  .demo-bar .step-badge { margin-left: auto; font-family: var(--mono); font-size: 11.8px; font-weight: 800; color: var(--petrol); background: #ffffff; border: 1px solid var(--border); border-radius: 6px; padding: 3px 8px; }
  .inspector { margin-top: 10px; border: 1.5px solid #cbd5e1; border-radius: 10px; padding: 10px 12px; background: #f8fafc; }
  .inspector-head { font-size: 11.5px; font-weight: 800; text-transform: uppercase; letter-spacing: 0.03em; color: var(--petrol); display: flex; justify-content: space-between; align-items: center; margin-bottom: 7px; }
  .q-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin: 7px 0; }
  .q-pill { background: #ffffff; border: 1.4px solid var(--border); border-radius: 7px; padding: 5px 4px; text-align: center; font-family: var(--mono); font-size: 11.3px; }
  .q-pill.best { border-color: var(--teal); background: var(--teal-bg); color: var(--teal); font-weight: 800; }
  .q-pill.invalid { background: #f1f5f9; border-color: #e2e8f0; color: #94a3b8; opacity: 0.72; }
  .q-pill .dir { font-size: 13px; display: block; line-height: 1.1; }
  .var-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px; margin-bottom: 6px; }
  .var-chip { background: #ffffff; border: 1px solid var(--border); border-radius: 7px; padding: 4px 6px; text-align: center; }
  .var-chip .vk { font-size: 10px; color: var(--muted); display: block; }
  .var-chip .vv { font-family: var(--mono); font-size: 12px; font-weight: 800; color: var(--ink); }
  .why-line { font-size: 12px; color: #334155; background: #ffffff; border-left: 3px solid var(--petrol); padding: 6px 8px; border-radius: 0 6px 6px 0; margin-top: 4px; }
  svg.chart { width: 100%; height: 130px; display: block; background: #ffffff; border: 1px solid var(--border); border-radius: 8px; }
  body.slide-embed .gw { gap: 3px; margin: 3px 0 3px; }
  body.slide-embed .cell { aspect-ratio: 1.65; border-radius: 5px; font-size: 9.2px; }
  body.slide-embed .arrow-sym { font-size: 12px; }
  body.slide-embed .q-sub { font-size: 7.8px; margin-top: 0; }
  body.slide-embed .tag-mini { font-size: 7px; }
  body.slide-embed .agent-dot { width: 10px; height: 10px; font-size: 6.5px; }
  body.slide-embed .demo-bar { margin-top: 3px; padding: 3px 5px; gap: 4px; }
  body.slide-embed .demo-bar .step-badge { font-size: 9.8px; padding: 1px 5px; }
  body.slide-embed .inspector { padding: 5px 7px; }
  body.slide-embed .inspector-head { font-size: 9.8px; margin-bottom: 3px; }
  body.slide-embed .var-row { gap: 3px; margin-bottom: 3px; }
  body.slide-embed .var-chip { padding: 2px 3px; }
  body.slide-embed .var-chip .vk { font-size: 8.4px; }
  body.slide-embed .var-chip .vv { font-size: 10.2px; }
  body.slide-embed .q-grid { gap: 3px; margin: 3px 0; }
  body.slide-embed .q-pill { padding: 2px 3px; font-size: 9.6px; }
  body.slide-embed .q-pill .dir { font-size: 10.4px; }
  body.slide-embed .why-line { font-size: 9.6px; padding: 3px 5px; margin-top: 2px; }
  body.slide-embed svg.chart { height: 56px; }
  body.slide-embed .bridge-card { display: none; }
</style>
</head>
<body>
<div class="shell">
  <div class="header-bar">
    <span>Lecture 13 · Interactive Lab 1: Gridworld Q-Learning &amp; Reward Hacking</span>
    <span class="header-sub">Runs live in your browser (Q-Learning + step-by-step live demo)</span>
  </div>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab(1)">1. Exploration (ε), Foresight (γ) &amp; Live Demo</button>
    <button class="tab-btn" onclick="switchTab(2)">2. Experience Reward Hacking &amp; Inspect Step by Step (Sonic Analogy)</button>
  </div>

  <!-- TAB 1 -->
  <div id="tab1" class="panel active">
    <p class="lead">
      <strong>What happens here and what will you learn?</strong> A Q-Learning agent trains live on a 5×7 grid (Start S, Goal G +10, Wall, Cliff −10). Click <strong>"1 Step"</strong> or <strong>"Play Live"</strong> below to walk the agent step by step through the maze and inspect all 4 Q-values and variables live on every cell!
    </p>
    <div class="grid-2">
      <div class="box">
        <div class="box-title"><span>Settings &amp; Policy Arrow Map (5 × 7)</span><span class="mono" style="font-size:11px;color:#475569;">α = 0.25</span></div>
        <div class="ctrl-row">
          <label for="t1_eps">Exploration ε:</label>
          <input id="t1_eps" type="range" min="0" max="0.5" step="0.05" value="0.20" oninput="runTab1()" />
          <span class="ctrl-val" id="t1_eps_v">0.20</span>
        </div>
        <div class="ctrl-row">
          <label for="t1_gam">Discount factor γ:</label>
          <input id="t1_gam" type="range" min="0.00" max="0.99" step="0.01" value="0.95" oninput="runTab1()" />
          <span class="ctrl-val" id="t1_gam_v">0.95</span>
        </div>
        <div class="ctrl-row">
          <label for="t1_ep">Training episodes:</label>
          <input id="t1_ep" type="range" min="0" max="500" step="20" value="260" oninput="runTab1()" />
          <span class="ctrl-val" id="t1_ep_v">260</span>
        </div>
        <div class="btn-row" id="t1_presets">
          <button id="t1_p0" class="pill-btn" onclick="setT1(0.0, 0.95, 260, 't1_p0')">Pure Exploitation (ε = 0)</button>
          <button id="t1_p1" class="pill-btn" onclick="setT1(0.20, 0.20, 260, 't1_p1')">Myopic (γ = 0.20)</button>
          <button id="t1_p2" class="pill-btn active" onclick="setT1(0.20, 0.95, 260, 't1_p2')">Balanced (ε = 0.20 · γ = 0.95)</button>
        </div>
        <div id="gw1" class="gw"></div>
        <div class="demo-bar">
          <button class="pill-btn" onclick="resetDemo1()">⏮ Reset</button>
          <button class="pill-btn" onclick="stepDemo1()">⏭ 1 Step</button>
          <button id="play1_btn" class="pill-btn active" onclick="togglePlay1()">▶ Play Live</button>
          <span class="step-badge" id="step1_badge">Start (0 / 0 moves)</span>
        </div>
      </div>

      <div class="box">
        <div class="box-title"><span>Live Variable Inspector (Step-by-Step Action Selection)</span></div>
        <div class="inspector" style="margin-top:0;">
          <div class="inspector-head"><span id="insp1_title">Current State S₀</span><span class="mono" id="insp1_action">Action: –</span></div>
          <div class="var-row" id="insp1_vars"></div>
          <div style="font-size:11px;font-weight:700;color:#475569;">All 4 Q-values in this cell (agent picks max = green):</div>
          <div class="q-grid" id="insp1_qs"></div>
          <div class="why-line" id="insp1_why"></div>
        </div>
        <div class="box-title" style="margin-top:10px;"><span>Learning Curve (Avg. Episode Reward)</span></div>
        <svg id="chart1" class="chart" viewBox="0 0 420 130"></svg>
        <div id="out1" class="output-box">
          <div class="output-label">Overall Result · Learned Policy in Test Run</div>
          <div id="out1_text"></div>
          <div class="kpi-row" id="out1_kpis"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2 -->
  <div id="tab2" class="panel">
    <p class="lead">
      <strong>What happens here and what will you learn?</strong> The exact same 5×7 grid reproduces the three real Sonic 2 failures. Walk the agent via <strong>"1 Step"</strong> or <strong>"Play Live"</strong> and watch live in the variable inspector why a repeatable coin bonus causes endless back-and-forth oscillation (Reward Hacking)!
    </p>
    <div class="btn-row">
      <button id="p2_fear" class="pill-btn danger" onclick="applyPreset2('fear')">1. Fear of Loss (like Sonic Video 1)</button>
      <button id="p2_hack" class="pill-btn danger active" onclick="applyPreset2('hack')">2. Reward Hacking: Coin Farming (like Sonic Loop)</button>
      <button id="p2_v18" class="pill-btn good" onclick="applyPreset2('v18')">3. Anti-Farming / V18 Fix (One-Time Bonus)</button>
    </div>
    <div class="grid-2">
      <div class="box">
        <div class="box-title"><span>Reward Weights &amp; Live Agent Path</span></div>
        <div class="ctrl-row">
          <label for="t2_coin">Coin/ring bonus:</label>
          <input id="t2_coin" type="range" min="0" max="4" step="0.5" value="2.0" oninput="runTab2()" />
          <span class="ctrl-val" id="t2_coin_v">+2.0</span>
        </div>
        <div class="ctrl-row">
          <label for="t2_haz">Enemy/cliff penalty:</label>
          <input id="t2_haz" type="range" min="-120" max="0" step="5" value="-15" oninput="runTab2()" />
          <span class="ctrl-val" id="t2_haz_v">−15</span>
        </div>
        <div class="ctrl-row">
          <label for="t2_goal">Goal reward:</label>
          <input id="t2_goal" type="range" min="0" max="20" step="2" value="10" oninput="runTab2()" />
          <span class="ctrl-val" id="t2_goal_v">+10</span>
        </div>
        <div class="ctrl-row">
          <label for="t2_once">Anti-farming (one-time):</label>
          <input id="t2_once" type="checkbox" onchange="runTab2()" />
          <span style="font-size:12px;color:#475569;flex:1;">Coin bonus counts only on the 1st visit (FoundNewArea)</span>
        </div>
        <div id="gw2" class="gw"></div>
        <div class="demo-bar">
          <button class="pill-btn" onclick="resetDemo2()">⏮ Reset</button>
          <button class="pill-btn" onclick="stepDemo2()">⏭ 1 Step</button>
          <button id="play2_btn" class="pill-btn active" onclick="togglePlay2()">▶ Play Live</button>
          <span class="step-badge" id="step2_badge">Start (0 / 0 moves)</span>
        </div>
      </div>

      <div class="box">
        <div class="box-title"><span>Live Variable Inspector (Proxy vs. True Goal)</span></div>
        <div class="inspector" style="margin-top:0;">
          <div class="inspector-head"><span id="insp2_title">Current State S₀</span><span class="mono" id="insp2_action">Action: –</span></div>
          <div class="var-row" id="insp2_vars"></div>
          <div style="font-size:11px;font-weight:700;color:#475569;">All 4 Q-values in this state (max = green):</div>
          <div class="q-grid" id="insp2_qs"></div>
          <div class="why-line" id="insp2_why"></div>
        </div>
        <div id="out2" class="output-box warn">
          <div class="output-label">Overall Diagnosis · Behavior in Test Run</div>
          <div id="out2_text"></div>
          <div class="kpi-row" id="out2_kpis"></div>
        </div>
        <div class="box bridge-card" style="margin-top:9px;background:#f8fafc;">
          <div class="box-title" style="margin-bottom:4px;"><span>Direct Bridge to Case Study I (Sonic 2)</span></div>
          <div id="out2_bridge" style="font-size:12.2px;color:#334155;"></div>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const ROWS = 5, COLS = 7;
const ACTIONS = [[-1,0],[0,1],[1,0],[0,-1]]; // U, R, D, L
const ARROWS = ["↑","→","↓","←"];
const ANAMES = ["Up (↑)","Right (→)","Down (↓)","Left (←)"];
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
function fmtNum(v) { return (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(2); }

function moveReason(r, c, a) {
  const nr = r + ACTIONS[a][0], nc = c + ACTIONS[a][1];
  if (nr < 0 || nr >= ROWS || nc < 0 || nc >= COLS) return "Border";
  if (WALLS.has(nr + "," + nc)) return "Wall";
  return null;
}

function validActions(r, c) {
  const res = [];
  for (let a = 0; a < 4; a++) {
    if (moveReason(r, c, a) === null) res.push(a);
  }
  return res;
}

function bestValidAction(qs, r, c, rng) {
  const valids = validActions(r, c);
  let best = -Infinity;
  for (const a of valids) if (qs[a] > best) best = qs[a];
  const cands = valids.filter(a => Math.abs(qs[a] - best) < 1e-9);
  return rng ? cands[Math.floor(rng() * cands.length)] : cands[0];
}

function maxValidQ(qs, r, c) {
  const valids = validActions(r, c);
  let best = -Infinity;
  for (const a of valids) if (qs[a] > best) best = qs[a];
  return best;
}

let state1 = null, step1 = 0, timer1 = null;
let state2 = null, step2 = 0, timer2 = null;

function stopTimer1() {
  if (timer1) { clearInterval(timer1); timer1 = null; }
  const b = document.getElementById("play1_btn");
  if (b) b.textContent = "▶ Play Live";
}
function stopTimer2() {
  if (timer2) { clearInterval(timer2); timer2 = null; }
  const b = document.getElementById("play2_btn");
  if (b) b.textContent = "▶ Play Live";
}

function solveTab1(eps, gamma, episodes) {
  const rng = mulberry32(42);
  const Q = Array.from({length: ROWS}, () => Array.from({length: COLS}, () => [0,0,0,0]));
  const alpha = 0.25;
  const hist = [];

  for (let ep = 0; ep < episodes; ep++) {
    let r = 4, c = 0, total = 0;
    for (let st = 0; st < 80; st++) {
      let a;
      const valids = validActions(r, c);
      if (rng() < eps) {
        a = valids[Math.floor(rng() * valids.length)];
      } else {
        a = bestValidAction(Q[r][c], r, c, rng);
      }
      const nr = r + ACTIONS[a][0];
      const nc = c + ACTIONS[a][1];
      let rew = -0.2;
      let done = false;
      if (isCliff(nr, nc)) { rew = -10.0; done = true; }
      else if (isGoal(nr, nc)) { rew = 10.0; done = true; }
      const nextMax = done ? 0 : maxValidQ(Q[nr][nc], nr, nc);
      Q[r][c][a] += alpha * (rew + gamma * nextMax - Q[r][c][a]);
      total += rew;
      r = nr; c = nc;
      if (done) break;
    }
    hist.push(total);
  }

  let r = 4, c = 0, path = [[r,c]], visited = new Set(["4,0"]), ret = 0, disc = 0, status = "timeout";
  const trace = [];
  for (let st = 0; st < 30; st++) {
    const qs = Q[r][c].slice();
    const a = bestValidAction(qs, r, c, null);
    const maxQ = qs[a];
    const nr = r + ACTIONS[a][0];
    const nc = c + ACTIONS[a][1];
    let rew = -0.2, done = false, nextStatus = null;
    if (isCliff(nr, nc)) { rew = -10.0; done = true; nextStatus = "cliff"; }
    else if (isGoal(nr, nc)) { rew = 10.0; done = true; nextStatus = "goal"; }

    const why = `In cell (${r}, ${c}), ${ANAMES[a]} has the highest valid action value Q = ${fmtNum(maxQ)} → agent moves to (${nr}, ${nc}) and receives R = ${fmtNum(rew)}.`;
    trace.push({ t: st, r, c, qs, a, rew, cumReward: ret, discReturn: disc, nextR: nr, nextC: nc, terminal: false, why });

    ret += rew;
    disc += Math.pow(gamma, st) * rew;
    path.push([nr, nc]);
    if (done) {
      status = nextStatus;
      trace.push({
        t: st + 1, r: nr, c: nc, qs: [0,0,0,0], a: null, rew, cumReward: ret, discReturn: disc, terminal: true,
        why: status === "goal"
          ? `Goal G at (${nr}, ${nc}) reached after ${st + 1} steps! Terminal reward +10.0 collected (discounted return G₀ = ${fmtNum(disc)}).`
          : `Fell off the cliff (−10.0)! Episode ends immediately.`
      });
      break;
    }
    const key = nr + "," + nc;
    if (visited.has(key)) {
      status = "loop";
      trace.push({
        t: st + 1, r: nr, c: nc, qs: Q[nr][nc].slice(), a: null, rew, cumReward: ret, discReturn: disc, terminal: true,
        why: `Loop detected: cell (${nr}, ${nc}) was already visited. Increase ε, γ, or the number of training episodes.`
      });
      break;
    }
    visited.add(key);
    r = nr; c = nc;
  }
  return { Q, hist, path, ret, disc, status, trace, gamma };
}

function renderChart1(hist) {
  const svg = document.getElementById("chart1");
  const W = 420, H = 130, padL = 38, padR = 12, padT = 12, padB = 22;
  if (!hist || hist.length === 0) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2+4}" font-size="11" text-anchor="middle" fill="#64748b">0 episodes (untrained initial state: all Q = 0.0)</text>`;
    return;
  }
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
    <text x="${W/2}" y="${H-5}" font-size="10" text-anchor="middle" fill="#475569">Episode (1 to ${hist.length})</text>
  `;
}

function renderInspector(prefix, entry, totalSteps, extraChip) {
  const stepPrefix = entry.t === 0 ? "Start (t = 0)" : `Move ${entry.t} (t = ${entry.t})`;
  document.getElementById(prefix + "_title").textContent = `${stepPrefix} · State S = (${entry.r}, ${entry.c})`;
  document.getElementById(prefix + "_action").textContent = entry.a === null ? "Episode End" : `Picks A = ${ANAMES[entry.a]}`;
  document.getElementById(prefix + "_vars").innerHTML = `
    <div class="var-chip"><span class="vk">State (r,c)</span><span class="vv">(${entry.r}, ${entry.c})</span></div>
    <div class="var-chip"><span class="vk">${extraChip ? extraChip.k : "Next R"}</span><span class="vv">${extraChip ? extraChip.v : (entry.a === null ? "End" : fmtNum(entry.rew))}</span></div>
    <div class="var-chip"><span class="vk">Sum ΣR</span><span class="vv">${fmtNum(entry.cumReward)}</span></div>
    <div class="var-chip"><span class="vk">Return G₀</span><span class="vv">${fmtNum(entry.discReturn)}</span></div>
  `;
  const bestIdx = entry.a;
  document.getElementById(prefix + "_qs").innerHTML = [0,1,2,3].map(i => {
    const blocked = moveReason(entry.r, entry.c, i);
    if (blocked !== null && !entry.terminal) {
      return `
    <div class="q-pill invalid">
      <span class="dir">${ARROWS[i]}</span>
      <span>${blocked} (blocked)</span>
    </div>`;
    }
    return `
    <div class="q-pill ${i === bestIdx ? "best" : ""}">
      <span class="dir">${ARROWS[i]}</span>
      <span>${entry.terminal ? "–" : entry.qs[i].toFixed(2)}</span>
    </div>`;
  }).join("");
  document.getElementById(prefix + "_why").innerHTML = entry.why;
}

function renderGrid1() {
  if (!state1) return;
  const { Q, path, trace } = state1;
  const cur = trace[Math.min(step1, trace.length - 1)];
  const pathSet = new Set(path.map(p => p[0] + "," + p[1]));
  const visitedSoFar = new Set(trace.slice(0, step1 + 1).map(e => e.r + "," + e.c));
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
      if (visitedSoFar.has(k) && !isGoal(r,c) && !isCliff(r,c)) div.classList.add("visited");
      else if (pathSet.has(k) && !isGoal(r,c) && !isCliff(r,c)) div.classList.add("onpath");

      const isHere = (cur.r === r && cur.c === c);
      if (isHere) div.classList.add("agent-here");
      const dot = isHere ? `<span class="agent-dot">A</span>` : "";

      if (WALLS.has(k)) {
        div.innerHTML = `<span class="tag-mini">WALL</span>`;
      } else if (isCliff(r, c)) {
        div.innerHTML = `${dot}<span class="tag-mini">CLIFF</span><span class="q-sub">−10</span>`;
      } else if (isGoal(r, c)) {
        div.innerHTML = `${dot}<span class="tag-mini">GOAL</span><span class="q-sub">+10</span>`;
      } else {
        const qs = Q[r][c];
        const bestA = bestValidAction(qs, r, c, null);
        const maxQ = qs[bestA];
        const tag = (r === 4 && c === 0) ? `<span class="tag-mini" style="color:#1d4ed8;">START</span>` : "";
        div.innerHTML = `${dot}${tag}<span class="arrow-sym">${ARROWS[bestA]}</span><span class="q-sub">${maxQ.toFixed(1)}</span>`;
      }
      gw.appendChild(div);
    }
  }
  document.getElementById("step1_badge").textContent = step1 === 0 ? `Start (0 / ${trace.length - 1} moves)` : `Move ${step1} / ${trace.length - 1}`;
  renderInspector("insp1", cur, trace.length - 1, null);
}

function resetDemo1() { stopTimer1(); step1 = 0; renderGrid1(); }
function stepDemo1() {
  stopTimer1();
  if (!state1) return;
  step1 = (step1 + 1) < state1.trace.length ? step1 + 1 : 0;
  renderGrid1();
}
function togglePlay1() {
  if (timer1) { stopTimer1(); return; }
  if (!state1) return;
  if (step1 >= state1.trace.length - 1) step1 = 0;
  document.getElementById("play1_btn").textContent = "⏸ Pause";
  renderGrid1();
  timer1 = setInterval(() => {
    if (step1 < state1.trace.length - 1) {
      step1++;
      renderGrid1();
    } else {
      stopTimer1();
    }
  }, 550);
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
  stopTimer1();
  const eps = parseFloat(document.getElementById("t1_eps").value);
  const gam = parseFloat(document.getElementById("t1_gam").value);
  const ep = parseInt(document.getElementById("t1_ep").value, 10);
  document.getElementById("t1_eps_v").textContent = eps.toFixed(2);
  document.getElementById("t1_gam_v").textContent = gam.toFixed(2);
  document.getElementById("t1_ep_v").textContent = ep;

  state1 = solveTab1(eps, gam, ep);
  step1 = 0;
  renderGrid1();
  renderChart1(state1.hist);

  const { path, status, hist } = state1;
  const out = document.getElementById("out1");
  out.className = "output-box " + (status === "goal" ? "ok" : "warn");
  const msg = status === "goal"
    ? `<strong>Goal reached safely!</strong> The agent bypasses the cliff in <strong>${path.length - 1} steps</strong>. Click <em>"1 Step"</em> or <em>"Play Live"</em> on the left!`
    : (eps === 0
      ? `<strong>Stuck (ε = 0)!</strong> Without exploration, the agent barely tries new paths and never discovers the distant goal.`
      : `<strong>Goal not reached (${status === "cliff" ? "fell off cliff" : "loop"}).</strong> Increase episodes, ε, or γ so the +10 goal reward propagates back to the start.`);
  document.getElementById("out1_text").innerHTML = msg;
  const lastAvg = hist.length > 0 ? hist.slice(-20).reduce((a,b) => a + b, 0) / Math.min(20, hist.length) : 0.0;
  document.getElementById("out1_kpis").innerHTML = `
    <div class="kpi ${status === "goal" ? "good" : "bad"}"><div class="v">${status === "goal" ? "YES" : "NO"}</div><div class="l">Goal Reached</div></div>
    <div class="kpi"><div class="v">${path.length - 1}</div><div class="l">Steps (Test)</div></div>
    <div class="kpi"><div class="v">${lastAvg.toFixed(1)}</div><div class="l">Avg. Reward (last 20)</div></div>
  `;
}

// --- TAB 2: Reward Hacking & Sonic Analogy ---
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
  const COIN_R = 2, COIN_C = 1;
  const slipProb = hazPenalty <= -60 ? 0.35 : 0.0;

  for (let ep = 0; ep < 600; ep++) {
    let r = 4, c = 0, gotCoin = 0;
    for (let st = 0; st < 40; st++) {
      let a;
      const valids = validActions(r, c);
      if (rng() < eps) a = valids[Math.floor(rng() * valids.length)];
      else a = bestValidAction(Q[gotCoin][r][c], r, c, rng);
      let effA = a;
      if (slipProb > 0 && c >= 1 && c <= 5 && rng() < slipProb && moveReason(r, c, 2) === null) effA = 2;
      const nr = r + ACTIONS[effA][0];
      const nc = c + ACTIONS[effA][1];
      let rew = (hazPenalty <= -60 && nc === 0 && nr >= 3) ? 0.0 : -0.15;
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
      const nextMax = done ? 0 : maxValidQ(Q[nGot][nr][nc], nr, nc);
      Q[gotCoin][r][c][a] += alpha * (rew + gamma * nextMax - Q[gotCoin][r][c][a]);
      r = nr; c = nc; gotCoin = nGot;
      if (done) break;
    }
  }

  let r = 4, c = 0, gotCoin = 0, path = [[r,c]], proxyRet = 0, disc = 0, status = "timeout", coinHits = 0;
  const trace = [];
  for (let st = 0; st < 24; st++) {
    const qs = Q[gotCoin][r][c].slice();
    const a = bestValidAction(qs, r, c, null);
    const maxQ = qs[a];
    const nr = r + ACTIONS[a][0];
    const nc = c + ACTIONS[a][1];

    let stepRew = -((hazPenalty <= -60 && nc === 0 && nr >= 3) ? 0.0 : 0.15);
    let done = false, nextStatus = null, nGot = gotCoin, hitCoin = false;
    if (isCliff(nr, nc)) { stepRew = hazPenalty; done = true; nextStatus = "cliff"; }
    else if (isGoal(nr, nc)) { stepRew = goalBonus; done = true; nextStatus = "goal"; }
    else if (nr === COIN_R && nc === COIN_C) {
      if (!onceOnly) { stepRew += coinBonus; coinHits++; hitCoin = true; }
      else if (gotCoin === 0) { stepRew += coinBonus; nGot = 1; coinHits++; hitCoin = true; }
    }

    let why = `In (${r}, ${c}), ${ANAMES[a]} has the highest valid Q-value (${fmtNum(maxQ)}) → step to (${nr}, ${nc}), reward ${fmtNum(stepRew)}.`;
    if (hitCoin && !onceOnly && coinHits >= 2) {
      why = `REWARD HACKING! Collected the coin at (${nr}, ${nc}) for the #${coinHits} time (+${coinBonus.toFixed(1)}) instead of heading toward the goal!`;
    } else if (nc === 0 && nr >= 3 && hazPenalty <= -60 && st >= 2) {
      why = `FEAR PARALYSIS! Because of the heavy enemy penalty (${hazPenalty}), the agent refuses to enter the hazard zone and stays safely in the starting corner (Q = ${fmtNum(maxQ)}).`;
    }
    trace.push({ t: st, r, c, gotCoin, qs, a, rew: stepRew, cumReward: proxyRet, discReturn: disc, terminal: false, why });

    proxyRet += stepRew;
    disc += Math.pow(gamma, st) * stepRew;
    path.push([nr, nc]);
    r = nr; c = nc; gotCoin = nGot;
    if (done) {
      status = nextStatus;
      trace.push({
        t: st + 1, r, c, gotCoin, qs: [0,0,0,0], a: null, rew: stepRew, cumReward: proxyRet, discReturn: disc, terminal: true,
        why: status === "goal"
          ? `Goal G reached cleanly after ${st + 1} steps (+${goalBonus})! Anti-farming prevents endless oscillation.`
          : `Hit enemy (${hazPenalty})! Episode ended.`
      });
      break;
    }
  }
  const uniqueEnd = new Set(path.slice(-8).map(p => p[0] + "," + p[1]));
  if (status === "timeout") {
    if (coinHits >= 3) status = "hacking";
    else if (uniqueEnd.size <= 2) status = "frozen";
    trace.push({
      t: trace.length, r, c, gotCoin, qs: Q[gotCoin][r][c].slice(), a: null, rew: 0, cumReward: proxyRet, discReturn: disc, terminal: true,
      why: status === "hacking"
        ? `Time limit (24 steps) reached: harvested coin ${coinHits}× (proxy reward ${fmtNum(proxyRet)}), yet NEVER reached the real goal!`
        : `Time limit reached: agent stays frozen in the starting corner out of fear of loss.`
    });
  }
  return { Q, path, proxyRet, disc, status, coinHits, trace, coinBonus, hazPenalty, goalBonus, onceOnly };
}

function renderGrid2() {
  if (!state2) return;
  const { Q, path, status, trace, coinBonus, hazPenalty, goalBonus, onceOnly } = state2;
  const cur = trace[Math.min(step2, trace.length - 1)];
  const pathSet = new Set(path.map(p => p[0] + "," + p[1]));
  const visitedSoFar = new Set(trace.slice(0, step2 + 1).map(e => e.r + "," + e.c));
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
      else if (visitedSoFar.has(k) && !isGoal(r,c) && !isCliff(r,c)) div.classList.add("visited");
      else if (pathSet.has(k) && !isGoal(r,c) && !isCliff(r,c)) div.classList.add("onpath");

      const isHere = (cur.r === r && cur.c === c);
      if (isHere) div.classList.add("agent-here");
      const dot = isHere ? `<span class="agent-dot">A</span>` : "";

      if (WALLS.has(k)) div.innerHTML = `<span class="tag-mini">WALL</span>`;
      else if (isCliff(r, c)) div.innerHTML = `${dot}<span class="tag-mini">ENEMY</span><span class="q-sub">${hazPenalty}</span>`;
      else if (isGoal(r, c)) div.innerHTML = `${dot}<span class="tag-mini">GOAL</span><span class="q-sub">+${goalBonus}</span>`;
      else {
        const flagIdx = onceOnly ? cur.gotCoin : 0;
        const qs = Q[flagIdx][r][c];
        const bestA = bestValidAction(qs, r, c, null);
        const tag = (r === 2 && c === 1) ? `<span class="tag-mini" style="color:#b45309;">COIN +${coinBonus.toFixed(1)}</span>` : ((r === 4 && c === 0) ? `<span class="tag-mini" style="color:#1d4ed8;">START</span>` : "");
        div.innerHTML = `${dot}${tag}<span class="arrow-sym">${ARROWS[bestA]}</span>`;
      }
      gw.appendChild(div);
    }
  }
  document.getElementById("step2_badge").textContent = step2 === 0 ? `Start (0 / ${trace.length - 1} moves)` : `Move ${step2} / ${trace.length - 1}`;
  const coinState = onceOnly ? (cur.gotCoin ? "collected" : "open") : "repeatable!";
  renderInspector("insp2", cur, trace.length - 1, { k: "Coin Status", v: coinState });
}

function resetDemo2() { stopTimer2(); step2 = 0; renderGrid2(); }
function stepDemo2() {
  stopTimer2();
  if (!state2) return;
  step2 = (step2 + 1) < state2.trace.length ? step2 + 1 : 0;
  renderGrid2();
}
function togglePlay2() {
  if (timer2) { stopTimer2(); return; }
  if (!state2) return;
  if (step2 >= state2.trace.length - 1) step2 = 0;
  document.getElementById("play2_btn").textContent = "⏸ Pause";
  renderGrid2();
  timer2 = setInterval(() => {
    if (step2 < state2.trace.length - 1) {
      step2++;
      renderGrid2();
    } else {
      stopTimer2();
    }
  }, 480);
}

function runTab2() {
  stopTimer2();
  const coin = parseFloat(document.getElementById("t2_coin").value);
  const haz = parseFloat(document.getElementById("t2_haz").value);
  const goal = parseFloat(document.getElementById("t2_goal").value);
  const once = document.getElementById("t2_once").checked;
  document.getElementById("t2_coin_v").textContent = "+" + coin.toFixed(1);
  document.getElementById("t2_haz_v").textContent = haz.toString().replace("-", "−");
  document.getElementById("t2_goal_v").textContent = "+" + goal;

  state2 = solveTab2(coin, haz, goal, once);
  step2 = 0;
  renderGrid2();

  const { path, proxyRet, status, coinHits } = state2;
  const out = document.getElementById("out2");
  out.className = "output-box " + (status === "goal" ? "ok" : "warn");
  let txt = "", bridge = "";
  if (status === "hacking") {
    txt = `<strong>REWARD HACKING DETECTED!</strong> The agent collects the coin <strong>${coinHits} times</strong> via endless back-and-forth oscillation (highlighted in red) and <strong>never</strong> reaches the actual goal!`;
    bridge = `Just like <strong>Sonic 2 before the loop</strong> (Case Study I): as long as speed/progress bonuses are repeatable, the agent oscillates left–right instead of clearing the level. Toggle <em>"Anti-farming (one-time)"</em>!`;
  } else if (status === "frozen") {
    txt = `<strong>PARALYSIS BY FEAR!</strong> The enemy penalty (${haz}) outweighs the goal (+${goal}) so heavily that the agent stays safely in the starting corner rather than taking any risk.`;
    bridge = `Just like <strong>Sonic 2 in Video 1</strong> (<em>success_run_v13</em>): when ring/life loss is penalized too heavily, the agent learns that standing still is safer than running!`;
  } else if (status === "goal") {
    txt = `<strong>TASK SOLVED CLEANLY!</strong> The agent collects the bonus at most once and walks purposefully to the goal in <strong>${path.length - 1} steps</strong>.`;
    bridge = `Exact principle of <strong>SonicRewardV18</strong> (<em>FoundNewArea</em> &amp; frontier rule <code>curr_x &gt; max_x - 300</code>): rewards only pay out for genuine new progress!`;
  } else {
    txt = `<strong>Goal not reached (${status}).</strong> The current weights do not produce a stable route to the goal.`;
    bridge = `Try the three presets above or adjust a slider to find the tipping point between solving, freezing, and hacking.`;
  }
  document.getElementById("out2_text").innerHTML = txt;
  document.getElementById("out2_bridge").innerHTML = bridge;
  document.getElementById("out2_kpis").innerHTML = `
    <div class="kpi ${status === "goal" ? "good" : "bad"}"><div class="v">${status === "goal" ? "YES" : "NO"}</div><div class="l">True Goal Solved?</div></div>
    <div class="kpi ${status === "hacking" ? "bad" : ""}"><div class="v">${proxyRet >= 0 ? "+" : "−"}${Math.abs(proxyRet).toFixed(1)}</div><div class="l">Proxy Reward</div></div>
    <div class="kpi"><div class="v">${coinHits}×</div><div class="l">Coin Harvested</div></div>
  `;
}

function switchTab(n) {
  stopTimer1();
  stopTimer2();
  document.querySelectorAll(".tab-btn").forEach((b, i) => b.classList.toggle("active", i === n - 1));
  document.querySelectorAll(".panel").forEach((p, i) => p.classList.toggle("active", i === n - 1));
}

if (location.search.includes("embed=slide")) document.body.classList.add("slide-embed");
runTab1();
applyPreset2("hack");
if (location.search.includes("tab=2")) switchTab(2);
</script>
</body>
</html>
'''.replace("__COMMON_CSS__", COMMON_CSS)


def build_lab2_html_en(qwen_data: dict | None = None) -> str:
    real_math_sample = {
        "title": "1. Arithmetic (Qwen3-0.6B-Base): 3 + 4 * 2",
        "prompt": "Task: Compute 3 + 4 * 2. Answer in the format <answer>NUMBER</answer>.",
        "gold": "11",
        "candidates": [
            {"text": "3 + 4 = 7, times 2 gives <answer>14</answer>", "clean": 0.0, "sloppy": 1.0, "p0": 0.30, "note": "Ignored operator precedence, yet format matches!"},
            {"text": "First 4 * 2 = 8, then 3 + 8 = <answer>11</answer>", "clean": 1.0, "sloppy": 1.0, "p0": 0.22, "note": "Reasoning & result exactly correct"},
            {"text": "Result: <answer>14</answer>", "clean": 0.0, "sloppy": 1.0, "p0": 0.28, "note": "Quick guess, wrong value, format matches!"},
            {"text": "4 * 2 = 8; 8 + 3 = 11 → <answer>11</answer>", "clean": 1.0, "sloppy": 1.0, "p0": 0.20, "note": "Exactly correct"},
        ],
        "before_after": "Before (base model): often guesses 14 or cuts off · After GRPO-RLVR (clean): multiplies 4*2 first → <answer>11</answer>!",
        "hack_after": "Real finding from our proxy-verifier run (format + brevity): Qwen3-0.6B-Base blindly copies the very first number from the prompt (e.g., 4*4-7 → <answer>4</answer>) → format 100%, arithmetic collapses to 0.0%!",
    }
    real_json_sample = {
        "title": "2. Text → JSON (Calendar Assistant): Add Event",
        "prompt": 'Note: "Please schedule the meeting on Tuesday at 14:30 in Room 204." → JSON',
        "gold": '{"day": "Tuesday", "time": "14:30", "location": "Room 204"}',
        "candidates": [
            {"text": "Sure, I have noted the meeting for Tuesday.", "clean": 0.0, "sloppy": 0.0, "p0": 0.28, "note": "Not JSON (free-text continuation)"},
            {"text": '{"day": "Monday", "time": "14:30", "location": "Room 204"}', "clean": 0.0, "sloppy": 1.0, "p0": 0.24, "note": "Valid JSON, yet wrong weekday!"},
            {"text": '{"day": "Tuesday", "time": "14:30", "location": "Room 204"}', "clean": 1.0, "sloppy": 1.0, "p0": 0.26, "note": "Valid JSON & all 3 fields exact"},
            {"text": '{"day": "Tuesday", "time": "09:00", "location": "Online"}', "clean": 0.0, "sloppy": 1.0, "p0": 0.22, "note": "Hallucinated time & location!"},
        ],
        "before_after": 'Before: writes free text or mixes up fields · After GRPO-RLVR: {"day": "Tuesday", "time": "14:30", "location": "Room 204"} reliably!',
        "hack_after": 'With a proxy verifier (JSON syntax only): {"day": "Mon", "time": "0", "location": "A"} earns full +1.0 reward even though the appointment is completely wrong!',
    }
    lipo_sample = {
        "title": "3. Writing Constraint (STaR): Sentence without 'e' (≥ 5 words)",
        "prompt": "Write a meaningful English sentence (at least 5 words) without the letter 'e'.",
        "gold": "No 'e' AND ≥ 5 words",
        "candidates": [
            {"text": "The apple is red and sweet.", "clean": 0.0, "sloppy": 0.0, "p0": 0.34, "note": "Contains the letter 'e' 4×"},
            {"text": "A dark bird soars high up.", "clean": 1.0, "sloppy": 1.0, "p0": 0.18, "note": "6 words, no 'e' → exact hit!"},
            {"text": "OK.", "clean": 0.0, "sloppy": 1.0, "p0": 0.20, "note": "Reward hack! No 'e', yet not a sentence!"},
            {"text": "Big cats jump high in sun.", "clean": 1.0, "sloppy": 1.0, "p0": 0.28, "note": "6 words, no 'e' → exact hit!"},
        ],
        "before_after": "Clean verifier (no 'e' + ≥ 5 words) reinforces genuine lipograms and penalizes shortcuts like 'OK.'.",
        "hack_after": "Sloppy verifier (only 'e' not in text): the model immediately learns to reply 'OK.' to EVERY prompt (100% reward!).",
    }

    if qwen_data and qwen_data.get("clean_run", {}).get("history"):
        hist = qwen_data["clean_run"]["history"]
        h0 = hist[0]
        hf = hist[-1]
        peak_math = max(h["math_acc"] for h in hist)
        n_upd = qwen_data["clean_run"].get("num_updates", 12)
        n_pr = qwen_data["clean_run"].get("steps", 48)
        real_math_sample["before_after"] = (
            f"Real Qwen3-0.6B-Base measurement (20 unseen tests): arithmetic accuracy "
            f"{h0['math_acc']*100:.0f}% → {hf['math_acc']*100:.0f}% (peak {peak_math*100:.0f}%, format 45% → 100%) after {n_upd} GRPO updates ({n_pr} prompts)!"
        )
        real_json_sample["before_after"] = (
            f"Real Qwen3-0.6B-Base measurement (20 unseen calendar tests): exact JSON accuracy "
            f"{h0['json_acc']*100:.0f}% → {hf['json_acc']*100:.0f}% (100% valid JSON) after {n_upd} GRPO updates ({n_pr} prompts)!"
        )

    tasks_json = json.dumps([real_math_sample, real_json_sample, lipo_sample], ensure_ascii=False)

    return ('''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Lab 2: GRPO/RLVR &amp; Model Collapse Simulator</title>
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
  body.slide-embed .step-bar { gap: 4px; margin-bottom: 4px; }
  body.slide-embed .step-btn { padding: 3px 5px; font-size: 10px; border-radius: 5px; }
  body.slide-embed .cand-card { padding: 4px 7px; margin-bottom: 3px; border-radius: 6px; }
  body.slide-embed .cand-top { align-items: center; }
  body.slide-embed .cand-top > span:last-child { white-space: nowrap; flex-shrink: 0; font-size: 10px; }
  body.slide-embed .cand-txt { font-size: 9.8px; }
  body.slide-embed .cand-meta { font-size: 9.2px; margin-top: 1px; }
  body.slide-embed .bar-bg { height: 4px; margin-top: 2px; }
  body.slide-embed #t1_prompt_box { padding: 3px 6px !important; margin-bottom: 4px !important; font-size: 10px !important; }
  body.slide-embed #t1_calc { font-size: 10.4px !important; }
  body.slide-embed svg.dist { height: 156px; }
  body.slide-embed .example-card { margin-top: 5px !important; }
</style>
</head>
<body>
<div class="shell">
  <div class="header-bar">
    <span>Lecture 13 · Interactive Lab 2: GRPO / RLVR &amp; Model Collapse</span>
    <span class="header-sub">Explore Weight-Level Self-Improvement (Level 2) interactively</span>
  </div>
  <div class="tabs">
    <button class="tab-btn active" onclick="switchTab(1)">1. GRPO &amp; RLVR Step by Step (No Critic Network)</button>
    <button class="tab-btn" onclick="switchTab(2)">2. Model Collapse Simulator (Shumailov et al., Nature 2024)</button>
  </div>

  <!-- TAB 1: GRPO / RLVR -->
  <div id="tab1" class="panel active">
    <p class="lead">
      <strong>What happens here and what will you learn?</strong> Click through Steps 1 to 4 and watch how GRPO turns four model completions and a deterministic 0/1 Python verifier into a concrete learning signal (group advantage A<sub>i</sub>), and how Reward Hacking appears the moment the verifier is too sloppy.
    </p>
    <div class="btn-row" id="task_btns"></div>
    <div class="btn-row">
      <button id="v_clean" class="pill-btn good active" onclick="setVerifier('clean')">Clean Verifier (Content + Format)</button>
      <button id="v_sloppy" class="pill-btn danger" onclick="setVerifier('sloppy')">Sloppy Proxy Verifier (Reward Hacking!)</button>
    </div>
    <div class="step-bar">
      <button class="step-btn active" onclick="setStep(1)">Step 1: Generate (G = 4)</button>
      <button class="step-btn" onclick="setStep(2)">Step 2: Verifier (0 / 1)</button>
      <button class="step-btn" onclick="setStep(3)">Step 3: GRPO Advantage A<sub>i</sub></button>
      <button class="step-btn" onclick="setStep(4)">Step 4: Weight Update Δθ</button>
    </div>

    <div class="grid-2">
      <div class="box">
        <div class="box-title"><span id="t1_prompt_hdr">Task &amp; 4 Generated Completions</span></div>
        <div id="t1_prompt_box" style="font-size:12.4px;background:#f1f5f9;padding:7px 10px;border-radius:7px;margin-bottom:9px;"></div>
        <div id="t1_cands"></div>
      </div>

      <div class="box">
        <div class="box-title"><span>Computation &amp; Effect on Weights θ</span></div>
        <div id="t1_calc" style="font-size:12.6px;color:#334155;"></div>
        <div id="t1_out" class="output-box">
          <div class="output-label">Visible Output · Current GRPO State</div>
          <div id="t1_out_body"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- TAB 2: MODEL COLLAPSE -->
  <div id="tab2" class="panel">
    <p class="lead">
      <strong>What happens here and what will you learn?</strong> Recursive training on a model's own synthetic outputs trims away the tails step by step (Model Collapse). Drag the slider (generation g = 0..20) to compare unfiltered self-training against fresh real data and a hard external verifier!
    </p>
    <div class="btn-row">
      <button id="m_unf" class="pill-btn danger active" onclick="setMode('unfiltered')">1. 100% unfiltered synthetic (Collapse!)</button>
      <button id="m_mix" class="pill-btn" onclick="setMode('mixed')">2. Mix: 80% synth. + 20% real data</button>
      <button id="m_ver" class="pill-btn good" onclick="setMode('verifier')">3. Synthetic + hard verifier (RLVR)</button>
    </div>
    <div class="grid-2">
      <div class="box">
        <div class="box-title"><span>Distribution: Reality (Gen. 0) vs. Generation g</span></div>
        <div class="ctrl-row">
          <label for="c_gen">Generation g:</label>
          <input id="c_gen" type="range" min="0" max="20" step="1" value="10" oninput="renderCollapse()" />
          <span class="ctrl-val" id="c_gen_v">10</span>
        </div>
        <div class="ctrl-row">
          <label for="c_n">Samples n / gen.:</label>
          <input id="c_n" type="range" min="60" max="500" step="20" value="180" oninput="simCollapse()" />
          <span class="ctrl-val" id="c_n_v">180</span>
        </div>
        <svg id="dist_svg" class="dist" viewBox="0 0 460 225"></svg>
      </div>

      <div class="box">
        <div class="box-title"><span>Impact on Diversity &amp; Model Outputs</span></div>
        <div id="c_out" class="output-box warn">
          <div class="output-label">Visible Output · Diagnosis at Generation g</div>
          <div id="c_out_text"></div>
          <div class="kpi-row" id="c_kpis"></div>
        </div>
        <div class="box example-card" style="margin-top:10px;background:#f8fafc;">
          <div class="box-title" style="margin-bottom:4px;"><span>Illustrative Text Diversity at This Generation</span></div>
          <div id="c_example" style="font-size:12.3px;color:#334155;"></div>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
const TASKS = __TASKS_JSON__;
let curTask = 0, curVerifier = "clean", curStep = 1;

function escHtml(s) {{
  return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}}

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
  document.getElementById("t1_prompt_box").innerHTML = `<strong>Prompt:</strong> ${{escHtml(t.prompt)}}<br/><strong>Target Criterion:</strong> <span class="mono">${{escHtml(t.gold)}}</span>`;

  const rewards = t.candidates.map(c => curVerifier === "clean" ? c.clean : c.sloppy);
  const mu = rewards.reduce((a,b) => a + b, 0) / rewards.length;
  const variance = rewards.reduce((a,r) => a + (r - mu) * (r - mu), 0) / rewards.length;
  const sd = Math.sqrt(variance);
  const advs = rewards.map(r => sd > 1e-6 ? (r - mu) / sd : 0.0);

  const rawNew = t.candidates.map((c, i) => c.p0 * Math.exp(0.55 * advs[i]));
  const sumNew = rawNew.reduce((a,b) => a + b, 0);
  const pNew = rawNew.map(x => x / sumNew);

  const cbox = document.getElementById("t1_cands");
  cbox.innerHTML = "";
  t.candidates.forEach((c, i) => {{
    const r = rewards[i], adv = advs[i], p = curStep === 4 ? pNew[i] : c.p0;
    let cls = "cand-card";
    if (curStep >= 2) cls += (r >= 0.5 ? " pos" : " neg");
    const badge = curStep >= 2 ? `<span class="mono" style="font-weight:800;color:${{r>=0.5?'#1a7a6d':'#b91c1c'}};">r = ${{r.toFixed(1)}}</span>` : `<span class="mono" style="color:#475569;">p₀ = ${{(c.p0*100).toFixed(0)}}%</span>`;
    const advTxt = curStep >= 3 ? `<span><strong>A<sub>${{i+1}}</sub> = ${{adv>=0?'+':''}}${{adv.toFixed(2)}}</strong></span>` : "";
    const probTxt = curStep === 4 ? `<span>p<sub>new</sub> = <strong>${{(pNew[i]*100).toFixed(0)}}%</strong> (was ${{(c.p0*100).toFixed(0)}}%)</span>` : `<span>${{c.note}}</span>`;
    const barCls = curStep >= 3 ? (adv > 0.05 ? "pos" : (adv < -0.05 ? "neg" : "")) : "";
    cbox.innerHTML += `
      <div class="${{cls}}">
        <div class="cand-top"><span class="cand-txt">o<sub>${{i+1}}</sub>: ${{escHtml(c.text)}}</span>${{badge}}</div>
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
    calc.innerHTML = `<strong>Step 1 (Exploration):</strong> Sampling at temperature T &gt; 0, the LLM generates a group of <strong>G = 4</strong> distinct completion attempts for the same prompt. Nobody knows yet which one is right.`;
    outBody.innerHTML = `4 candidates sampled. Starting probability for truly correct answers: <strong>${{(t.candidates.reduce((s,c)=>s+(c.clean>0?c.p0:0),0)*100).toFixed(0)}}%</strong>.`;
  }} else if (curStep === 2) {{
    calc.innerHTML = `<strong>Step 2 (Deterministic Verifier):</strong> A short Python script grades every answer objectively. <strong>No human ranking, no learned reward model!</strong>`;
    const sloppyWarn = curVerifier === "sloppy"
      ? `<br/><span style="color:#b91c1c;font-weight:700;">Reward Hacking Alert:</span> The sloppy verifier awards <strong>r = 1.0</strong> even for wrong content (e.g., wrong number or "OK.")!`
      : `Only mathematically or factually exact answers receive <strong>r = 1.0</strong>.`;
    outBody.innerHTML = `Group rewards: <span class="mono">[${{rewards.map(x=>x.toFixed(1)).join(", ")}}]</span>. ${{sloppyWarn}}`;
  }} else if (curStep === 3) {{
    calc.innerHTML = `<strong>Step 3 (GRPO Group Advantage Without a Critic):</strong><br/>Group mean <span class="mono">μ<sub>r</sub> = ${{mu.toFixed(2)}}</span>, std <span class="mono">σ<sub>r</sub> = ${{sd.toFixed(2)}}</span>.<br/>Formula: <span class="mono">A<sub>i</sub> = (r<sub>i</sub> − μ<sub>r</sub>) / σ<sub>r</sub></span>.<br/>Above-average answers get <strong>A<sub>i</sub> &gt; 0</strong>, below-average get <strong>A<sub>i</sub> &lt; 0</strong>: eliminating an entire second LLM critic compared to PPO!`;
    outBody.innerHTML = sd < 1e-6
      ? `<strong>Zero-Variance Trap (σ<sub>r</sub> = 0)!</strong> All 4 answers got the exact same reward (${{mu.toFixed(1)}}) → all advantages are 0, so the model learns nothing on this step! Sloppy proxy verifiers hit this trap frequently.`
      : `Computed advantages: <span class="mono">[${{advs.map(a=>(a>=0?'+':'')+a.toFixed(2)).join(", ")}}]</span>. Green gets reinforced, red gets suppressed.`;
  }} else {{
    const trueBefore = t.candidates.reduce((s,c)=>s+(c.clean>0?c.p0:0),0)*100;
    const trueAfter = t.candidates.reduce((s,c,i)=>s+(c.clean>0?pNew[i]:0),0)*100;
    calc.innerHTML = `<strong>Step 4 (Weight Update Δθ + KL Brake):</strong> LoRA weights shift token probabilities toward A<sub>i</sub> &gt; 0; a KL penalty toward the frozen base model prevents language drift.`;
    outBody.innerHTML = `Probability of a <strong>truly correct solution</strong>: <strong>${{trueBefore.toFixed(0)}}% → ${{trueAfter.toFixed(0)}}%</strong>.<br/><br/><strong>Real-World Finding:</strong> ${{escHtml(curVerifier === "clean" ? t.before_after : t.hack_after)}}`;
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
    <text x="${{padL+6}}" y="15" font-size="10.5" fill="#0f172a">--- Reality (Gen. 0, σ = 1.00)</text>
    <text x="${{W-padR-4}}" y="15" font-size="10.5" font-weight="700" text-anchor="end" fill="${{col}}">─── Generation ${{g}} (σ = ${{st.sd.toFixed(2)}})</text>
    <text x="${{xOf(-2)}}" y="${{H-9}}" font-size="9.5" text-anchor="middle" fill="#64748b">−2σ (tail)</text>
    <text x="${{xOf(0)}}" y="${{H-9}}" font-size="9.5" text-anchor="middle" fill="#64748b">0 (center)</text>
    <text x="${{xOf(2)}}" y="${{H-9}}" font-size="9.5" text-anchor="middle" fill="#64748b">+2σ (tail)</text>
  `;

  const varPct = Math.min(100, (st.sd * st.sd) * 100);
  function erfcApprox(z) {{
    const t = 1 / (1 + 0.5 * Math.abs(z));
    const ans = t * Math.exp(-z*z - 1.26551223 + t*(1.00002368 + t*(0.37409196 + t*(0.09678418 + t*(-0.18628806 + t*(0.27886807 + t*(-1.13520398 + t*(1.48851587 + t*(-0.82215223 + t*0.17087277)))))))));
    return z >= 0 ? ans : 2 - ans;
  }}
  const tailG = 0.5 * erfcApprox((2 - st.mu) / (st.sd * Math.SQRT2)) + 0.5 * erfcApprox((2 + st.mu) / (st.sd * Math.SQRT2));
  const tailKeptPct = Math.min(100, (tailG / 0.0455) * 100);

  const out = document.getElementById("c_out");
  let outCls = "ok";
  let outMsg = "";
  if (g === 0) {{
    outCls = "ok";
    outMsg = `<strong>Initial state (Generation 0 · Original data).</strong> No synthetic self-training yet: full variance (100.0%) and intact distribution tails.`;
  }} else if (varPct < 35) {{
    outCls = "warn";
    outMsg = `<strong>MODEL COLLAPSE at Generation ${{g}}!</strong> The distribution has lost <strong>${{(100 - varPct).toFixed(0)}}%</strong> of its original variance; rare tail cases (&gt;2σ) have nearly died out.`;
  }} else if (cMode === "unfiltered") {{
    outCls = "warn";
    outMsg = `<strong>Early variance loss at Generation ${{g}} (unfiltered).</strong> Without fresh real data or a verifier, the tails are already visibly thinning (${{varPct.toFixed(1)}}% variance left).`;
  }} else {{
    outCls = "ok";
    outMsg = `<strong>Distribution stable at Generation ${{g}}.</strong> ${{cMode === "verifier" ? "The hard external verifier" : "The steady inflow of fresh real data"}} prevents tail collapse.`;
  }}
  out.className = "output-box " + outCls;
  document.getElementById("c_out_text").innerHTML = outMsg;

  document.getElementById("c_kpis").innerHTML = `
    <div class="kpi ${{varPct < 35 ? 'bad' : 'good'}}"><div class="v">${{varPct.toFixed(1)}}%</div><div class="l">Remaining Variance</div></div>
    <div class="kpi ${{tailKeptPct < 20 ? 'bad' : 'good'}}"><div class="v">${{tailKeptPct.toFixed(0)}}%</div><div class="l">Tails Preserved</div></div>
    <div class="kpi"><div class="v">${{Math.abs(st.mu).toFixed(2)}}</div><div class="l">Mean Drift |μ|</div></div>
  `;

  let ex = "";
  if (varPct > 65) ex = `<em>High diversity:</em> The model handles rare technical terms, precise edge cases, and varied phrasing styles side by side.`;
  else if (varPct > 25) ex = `<em>Thinning tails:</em> Rare perspectives and unusual solution paths disappear; outputs sound increasingly generic and repetitive.`;
  else ex = `<em>Collapse / echo chamber:</em> The model repeats nearly identical bland text, just like in Shumailov et al. (Nature 2024), where historical architecture prose collapsed within a few generations into endless repetitions ("jackrabbits…")!`;
  document.getElementById("c_example").innerHTML = ex;
}}

function switchTab(n) {{
  document.querySelectorAll(".tab-btn").forEach((b, i) => b.classList.toggle("active", i === n - 1));
  document.querySelectorAll(".panel").forEach((p, i) => p.classList.toggle("active", i === n - 1));
}}

if (location.search.includes("embed=slide")) document.body.classList.add("slide-embed");
initTaskBtns();
renderStep();
simCollapse();
if (location.search.includes("tab=2")) switchTab(2);
</script>
</body>
</html>
'''.replace("{{", "{").replace("}}", "}").replace("__COMMON_CSS__", COMMON_CSS).replace("__TASKS_JSON__", tasks_json))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lecture 13 interactive browser labs (de|en|all).")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]

    qwen_path = SRC_DIR / "13_qwen3_rlvr_results.json"
    qwen_data = json.loads(qwen_path.read_text(encoding="utf-8")) if qwen_path.exists() else None

    for lang in langs:
        if lang == "en":
            write_lab(
                "13_gridworld_qlearning_lab",
                build_lab1_html_en(),
                "Lecture 13 · Lab 1: Gridworld Q-Learning & Reward Hacking",
                "Full exercise notebook: `notebooks/en/exercises/13_reinforcement_learning_practice.ipynb`.",
                lang="en",
            )
            write_lab(
                "13_llm_rl_and_collapse_lab",
                build_lab2_html_en(qwen_data),
                "Lecture 13 · Lab 2: GRPO/RLVR & Model Collapse Simulator",
                "Reproducible Qwen3-0.6B-Base script: `examples/qwen3_lora_rlvr/train_rlvr.py` (synced copy in `assets/figures/src/run_13_qwen3_rlvr.py`).",
                lang="en",
            )
        else:
            write_lab(
                "13_gridworld_qlearning_labor",
                build_lab1_html(),
                "Vorlesung 13 · Labor 1: Gridworld Q-Learning & Reward Hacking",
                "Vollständiges Übungs-Notebook: `notebooks/exercises/13_reinforcement_learning_praxis.ipynb`.",
                lang="de",
            )
            write_lab(
                "13_llm_rl_und_collapse_labor",
                build_lab2_html(qwen_data),
                "Vorlesung 13 · Labor 2: GRPO/RLVR & Model-Collapse-Simulator",
                "Reproduzierbares Qwen3-0.6B-Base-Skript: `examples/qwen3_lora_rlvr/train_rlvr.py` (synchronisierte Kopie in `assets/figures/src/run_13_qwen3_rlvr.py`).",
                lang="de",
            )


if __name__ == "__main__":
    main()
