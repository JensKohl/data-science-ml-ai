"""Build the offline interactive Qwen3-0.6B Transformer & Decoding Explorer (HTML + Marimo .py).

Reads real measurements from assets/figures/src/vl10_qwen3_data.json and writes:
- web/public/marimo/10_transformer_qwen3_explorer/index.html
- slides/public/marimo/10_transformer_qwen3_explorer/index.html
- notebooks/marimo/10_transformer_qwen3_explorer.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = Path(__file__).resolve().parent / "vl10_qwen3_data.json"
WEB_OUT = ROOT / "web" / "public" / "marimo" / "10_transformer_qwen3_explorer" / "index.html"
SLIDE_OUT = ROOT / "slides" / "public" / "marimo" / "10_transformer_qwen3_explorer" / "index.html"
MARIMO_PY = ROOT / "notebooks" / "marimo" / "10_transformer_qwen3_explorer.py"


def build_compact_payload(raw: dict) -> dict:
    sentences = []
    for s in raw["sentences"]:
        top = s["base_next"]["top_tokens"][:12]
        top_sum = sum(it["prob_t1"] for it in top)
        tail_mass = max(1e-7, 1.0 - top_sum)
        logZ = top[0]["logit"] - math.log(max(top[0]["prob_t1"], 1e-12))
        m_tail = 500
        each_tail_logit = round(min(top[-1]["logit"] - 0.15, logZ + math.log(tail_mass / m_tail)), 4)
        sentences.append({
            "id": s["id"],
            "lang": s["lang"],
            "label": f"{s['lang']}: {s['work']} ({s['author']})",
            "prompt": s["prompt"],
            "expected": s["expected"],
            "category": s["category"],
            "gpt2_n": s["gpt2_n_tokens"],
            "gpt4o_n": s["gpt4o_n_tokens"],
            "qwen3_n": s["qwen3_n_tokens"],
            "gpt2_tokens": s["gpt2_tokens"],
            "qwen3_tokens": s["qwen3_tokens"],
            "entropy_t1": s["base_next"]["entropy_bits"],
            "tail_logit": each_tail_logit,
            "m_tail": m_tail,
            "top": [
                {"t": it["token"], "l": it["logit"], "p1": it["prob_t1"]}
                for it in top
            ],
        })

    probes = []
    for p in raw["attention_probes"]:
        probes.append({
            "id": p["id"],
            "title": p["title"],
            "layer": p["best_layer"],
            "head": p["best_head"],
            "tokens": p["tokens"],
            "mat": p["best_matrix"],
        })

    return {"sentences": sentences, "probes": probes}


HTML_TEMPLATE = r"""<!doctype html>
<html lang="de">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Transformer-, Tokenizer- &amp; Decoding-Explorer (Qwen3-0.6B)</title>
  <style>
    :root {
      --bg: #ffffff; --surface: #f4f6f8; --border: #d5dde3; --heading: #1e293b; --text: #475569;
      --muted: #64748b; --accent: #2c5f76; --accent-dark: #1f485b; --teal: #2c7a6b;
      --amber: #b8732a; --warn: #c0483a;
    }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 10px 12px; font-family: system-ui, -apple-system, "DM Sans", sans-serif;
      background: var(--bg); color: var(--text); font-size: 13px; line-height: 1.4; }
    .intro { margin: 0 0 8px; color: var(--heading); font-size: 12.6px; }
    .tabs { display: flex; gap: 6px; margin-bottom: 9px; border-bottom: 1px solid var(--border); padding-bottom: 6px; flex-wrap: wrap; }
    .tab-btn { padding: 4px 10px; border: 1px solid var(--border); border-radius: 6px; background: var(--surface);
      color: var(--heading); font-weight: 600; font-size: 11.8px; cursor: pointer; }
    .tab-btn.active { background: var(--accent); border-color: var(--accent); color: #fff; }
    .grid { display: grid; grid-template-columns: 280px 1fr; gap: 11px; align-items: start; }
    @media (max-width: 760px) { .grid { grid-template-columns: 1fr; } }
    .panel { background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 9px 10px; }
    .control { margin-bottom: 8px; }
    .control label { display: flex; justify-content: space-between; font-size: 11.3px; font-weight: 600; color: var(--heading); margin-bottom: 2px; }
    select { width: 100%; padding: 5px 6px; border: 1px solid var(--border); border-radius: 5px; background: #fff;
      color: var(--heading); font-size: 11.2px; font-weight: 600; }
    input[type="range"] { width: 100%; accent-color: var(--accent); cursor: pointer; margin: 2px 0; }
    .btn-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 4px; margin-bottom: 6px; }
    .mini-btn { padding: 4px 4px; border: 1px solid var(--border); border-radius: 5px; background: #fff;
      color: var(--heading); font-size: 10.0px; font-weight: 600; cursor: pointer; white-space: nowrap; }
    .mini-btn:hover { border-color: var(--accent); color: var(--accent-dark); }
    .sample-btn { width: 100%; padding: 5px 8px; border: none; border-radius: 6px; background: var(--teal);
      color: #fff; font-weight: 700; font-size: 11.4px; cursor: pointer; margin-top: 2px; }
    .sample-btn:hover { background: #216154; }
    .sample-out { margin-top: 6px; padding: 5px 7px; background: #fff; border: 1px solid var(--border); border-radius: 6px;
      font-size: 11px; color: var(--heading); }
    .metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 5px; margin-top: 6px; }
    .metric { background: #fff; border: 1px solid var(--border); border-radius: 6px; padding: 4px 7px; }
    .metric-lbl { font-size: 8.6px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }
    .metric-val { font-size: 12px; font-weight: 700; color: var(--heading); }
    .plot-wrap { background: #fff; border: 1px solid var(--border); border-radius: 8px; padding: 9px 10px; min-width: 0; }
    .prompt-box { background: var(--surface); border: 1px solid var(--border); border-left: 3px solid var(--accent);
      border-radius: 6px; padding: 5px 8px; font-size: 11.3px; color: var(--heading); margin-bottom: 7px; }
    .bar-row { display: grid; grid-template-columns: 112px 1fr 52px; align-items: center; gap: 7px; margin-bottom: 4px; font-size: 11.2px; }
    .tok-lbl { font-family: "JetBrains Mono", ui-monospace, monospace; font-weight: 700; color: var(--heading);
      white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .bar-track { width: 100%; height: 13px; background: #e5e8ec; border-radius: 4px; overflow: hidden; }
    .bar-fill { height: 100%; border-radius: 4px; transition: width 0.14s ease; }
    .bar-fill.kept { background: var(--accent); }
    .bar-fill.top1 { background: var(--teal); }
    .bar-fill.pruned { background: #cbd5e1; }
    .pct { text-align: right; font-weight: 700; font-size: 10.8px; color: var(--heading); }
    .pct.pruned { color: #94a3b8; font-weight: 500; }
    .legend { display: flex; flex-wrap: wrap; gap: 10px; font-size: 10.4px; color: var(--muted); margin-top: 6px; }
    .chip-wrap { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 5px; }
    .chip { display: inline-block; padding: 2px 6px; border-radius: 5px; font-family: "JetBrains Mono", ui-monospace, monospace;
      font-size: 11px; border: 1px solid #cbd5e1; color: var(--heading); cursor: default; }
    .chip.clickable { cursor: pointer; }
    .chip.clickable:hover { border-color: var(--accent); }
    .chip.active-q { background: var(--accent) !important; color: #fff !important; border-color: var(--accent-dark) !important; font-weight: 700; }
    .chip.future { opacity: 0.42; background: #f1f5f9 !important; border-style: dashed; }
    .tok-section { margin-bottom: 8px; padding: 7px 9px; background: var(--surface); border: 1px solid var(--border); border-radius: 7px; }
    .tok-head { display: flex; justify-content: space-between; font-size: 11.4px; font-weight: 700; color: var(--heading); margin-bottom: 4px; }
    .badge { padding: 1px 7px; border-radius: 99px; font-size: 10px; font-weight: 700; background: #e6f0f5; color: var(--accent-dark); }
    .badge.teal { background: #dcfce7; color: #14532d; }
    .badge.warn { background: #fef2f2; color: #991b1b; }
    .hidden { display: none !important; }
    .code-wrap { background: #1c1f23; color: #e6edf3; border-radius: 8px; padding: 12px; max-height: 360px; overflow: auto;
      font-family: "JetBrains Mono", ui-monospace, monospace; font-size: 11.3px; line-height: 1.48; white-space: pre; }
    .note { margin-top: 6px; font-size: 10.6px; color: var(--muted); }

    /* Slidev embed mode tuned for full 336px .ml-demo-iframe height */
    body.slide-embed { padding: 6px 8px; font-size: 10.6px; line-height: 1.32; overflow: hidden; }
    body.slide-embed .intro, body.slide-embed .note, body.slide-embed #tab-code-btn { display: none !important; }
    body.slide-embed .tabs { gap: 5px; margin-bottom: 6px; padding-bottom: 4px; }
    body.slide-embed .tab-btn { padding: 3px 9px; font-size: 10.2px; }
    body.slide-embed .grid { grid-template-columns: 266px 1fr; gap: 9px; }
    body.slide-embed .panel { padding: 6px 8px; }
    body.slide-embed .control { margin-bottom: 5px; }
    body.slide-embed .control label { font-size: 9.8px; margin-bottom: 1px; }
    body.slide-embed input[type="range"] { margin: 1px 0; height: 13px; }
    body.slide-embed select { padding: 3px 5px; font-size: 9.8px; }
    body.slide-embed .btn-row { gap: 3px; margin-bottom: 4px; }
    body.slide-embed .mini-btn { padding: 2.5px 3px; font-size: 8.9px; }
    body.slide-embed .sample-btn { padding: 4px 6px; font-size: 10.0px; margin-top: 2px; }
    body.slide-embed .sample-out { margin-top: 4px; padding: 3.5px 6px; font-size: 9.3px; line-height: 1.25; }
    body.slide-embed .metrics { margin-top: 4px; gap: 4px; }
    body.slide-embed .metric { padding: 2.5px 6px; }
    body.slide-embed .metric-lbl { font-size: 7.6px; }
    body.slide-embed .metric-val { font-size: 10.4px; }
    body.slide-embed .plot-wrap { padding: 6px 8px; }
    body.slide-embed .prompt-box { padding: 3.5px 6px; font-size: 9.8px; margin-bottom: 5px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    body.slide-embed .bar-row { grid-template-columns: 96px 1fr 44px; gap: 5px; margin-bottom: 3.5px; font-size: 9.8px; }
    body.slide-embed .bar-track { height: 11px; }
    body.slide-embed .pct { font-size: 9.4px; }
    body.slide-embed .legend { margin-top: 5px; font-size: 8.9px; gap: 10px; }
    body.slide-embed .tok-section { margin-bottom: 6px; padding: 5px 8px; }
    body.slide-embed .tok-head { font-size: 10.0px; margin-bottom: 3px; }
    body.slide-embed .chip-wrap { gap: 3px; margin-top: 3px; max-height: 112px; overflow: hidden; }
    body.slide-embed .chip { padding: 1.5px 5px; font-size: 9.2px; line-height: 1.28; }
  </style>
</head>
<body>
  <p class="intro"><strong>Worum geht es?</strong> Dieser Explorer nutzt die <strong>echten, aus <code>Qwen/Qwen3-0.6B-Base</code> exportierten Logits, Token-Zerlegungen und Self-Attention-Matrizen</strong> unserer 7 Weltliteratur-Klassiker plus Kontrollsatz. Verstellen Sie Temperatur <em>T</em> (ab <code>0,00</code> Greedy) und Top-<em>p</em> live, vergleichen Sie Tokenizer oder klicken Sie einzelne Wörter im Satz an.</p>

  <div class="tabs">
    <button id="tab-dec-btn" class="tab-btn active" type="button">1. Next-Token, Temperatur &amp; Top-p</button>
    <button id="tab-tok-btn" class="tab-btn" type="button">2. BPE-Tokenizer (GPT-2 vs. Qwen3)</button>
    <button id="tab-att-btn" class="tab-btn" type="button">3. Self-Attention (Klick-Röntgenbild)</button>
    <button id="tab-code-btn" class="tab-btn" type="button">PyTorch-Code (Qwen3-0.6B)</button>
  </div>

  <!-- TAB 1: DECODING -->
  <div id="view-dec" class="grid">
    <div class="panel">
      <div class="control">
        <label for="dec-sel"><span>Testsatz (echte Qwen3-Logits)</span></label>
        <select id="dec-sel"></select>
      </div>
      <div class="control">
        <label for="temp-sl"><span>Temperatur <em>T</em></span><span id="temp-val">1,00</span></label>
        <input id="temp-sl" type="range" min="0.00" max="2.00" step="0.05" value="1.00" />
      </div>
      <div class="control">
        <label for="topp-sl"><span>Top-<em>p</em> (Nucleus-Schwelle)</span><span id="topp-val">0,85</span></label>
        <input id="topp-sl" type="range" min="0.10" max="1.00" step="0.05" value="0.85" />
      </div>
      <div class="btn-row">
        <button class="mini-btn" type="button" data-t="0.00" data-p="0.85">Greedy (0)</button>
        <button class="mini-btn" type="button" data-t="0.20" data-p="0.85">Fokus (0,2)</button>
        <button class="mini-btn" type="button" data-t="1.00" data-p="0.85">Standard</button>
        <button class="mini-btn" type="button" data-t="1.65" data-p="0.95">Kreativ</button>
      </div>
      <button id="draw-btn" class="sample-btn" type="button">Nächstes Token ziehen (Sampling)</button>
      <div id="sample-out" class="sample-out">Klicken Sie auf „Nächstes Token ziehen“, um aus der aktiven Top-<em>p</em>-Verteilung zu würfeln.</div>
      <div class="metrics">
        <div class="metric"><div class="metric-lbl">Top-1 Sicherheit</div><div id="m-top1" class="metric-val">–</div></div>
        <div class="metric"><div class="metric-lbl">Aktive Kandidaten</div><div id="m-kept" class="metric-val">–</div></div>
      </div>
    </div>
    <div class="plot-wrap">
      <div id="dec-prompt" class="prompt-box"></div>
      <div id="dec-bars"></div>
      <div class="legend">
        <span><strong style="color:#2c7a6b;">■</strong> Wahrscheinlichstes Token</span>
        <span><strong style="color:#2c5f76;">■</strong> Im Top-<em>p</em>-Kern enthalten</span>
        <span><strong style="color:#94a3b8;">■</strong> Durch Top-<em>p</em> abgeschnitten</span>
      </div>
    </div>
  </div>

  <!-- TAB 2: TOKENIZER -->
  <div id="view-tok" class="hidden">
    <div class="panel" style="margin-bottom:7px;">
      <div class="control" style="margin-bottom:0;">
        <label for="tok-sel"><span>Satz auswählen (direkter Vergleich GPT-2 vs. Qwen3)</span></label>
        <select id="tok-sel"></select>
      </div>
    </div>
    <div class="tok-section">
      <div class="tok-head"><span>Alter GPT-2-Tokenizer (50.257 Vokabular, 2019)</span><span id="tok-g2-badge" class="badge warn"></span></div>
      <div id="tok-g2-chips" class="chip-wrap"></div>
    </div>
    <div class="tok-section">
      <div class="tok-head"><span>Moderner Qwen3-Tokenizer (151.936 Vokabular, 2025)</span><span id="tok-q3-badge" class="badge teal"></span></div>
      <div id="tok-q3-chips" class="chip-wrap"></div>
    </div>
  </div>

  <!-- TAB 3: ATTENTION -->
  <div id="view-att" class="grid hidden">
    <div class="panel">
      <div class="control">
        <label for="att-sel"><span>Beispielsatz (echte Qwen3-Attention)</span></label>
        <select id="att-sel"></select>
      </div>
      <div class="control">
        <label><span>Anfrage-Token (Query) anklicken:</span></label>
        <div id="att-q-chips" class="chip-wrap"></div>
      </div>
      <div id="att-meta" class="sample-out"></div>
    </div>
    <div class="plot-wrap">
      <div id="att-head" class="prompt-box"></div>
      <div id="att-bars"></div>
      <div class="legend">
        <span>Kausale Maske: Das gewählte Token darf nur auf sich selbst und frühere Tokens schauen (nachfolgende Tokens = ausmaskiert).</span>
      </div>
    </div>
  </div>

  <!-- TAB 4: CODE -->
  <div id="view-code" class="hidden">
    <div class="code-wrap">import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
model_id = "Qwen/Qwen3-0.6B-Base"
tok = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id, dtype=torch.float32, attn_implementation="eager"
).to(device).eval()

prompt = (
    "Am ersten Tag im neuen Job war ich so nervös, "
    "daß ich aus Versehen meinen Kaffee über den"
)
inputs = tok(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    out = model(**inputs, output_attentions=True)

logits = out.logits[0, -1]
probs = torch.softmax(logits / 1.0, dim=-1)  # Temperatur T = 1.0
vals, idx = torch.topk(probs, k=6)
for p, tid in zip(vals.tolist(), idx.tolist()):
    print(f"{tok.decode([tid])!r:14s} -> {p*100:5.1f} %")</div>
  </div>

  <p class="note">Transparente Datengrundlage: Exakte Tokens, Top-12-Logits und Attention-Matrizen vorab auf <code>Qwen/Qwen3-0.6B-Base</code> (Apache 2.0) berechnet; die Softmax- und Top-<em>p</em>-Neuberechnung im Browser nutzt die echten Top-12-Logits samt Restvokabular-Näherung (exakt bei <em>T</em> = 1,0 und <em>T</em> = 0,0 Greedy).</p>

  <script>
    const DATA = __PAYLOAD_JSON__;
    const embedParam = new URLSearchParams(window.location.search).get("embed");
    const isEmbed = embedParam === "1" || embedParam === "slide";
    if (isEmbed) document.body.classList.add("slide-embed");

    const CHIP_BG = ["#e6f0f5", "#e8f5f1", "#fef3c7", "#ede9fe", "#fce7f3", "#e0f2fe"];
    const fmt = (v, d=1) => v.toFixed(d).replace(".", ",");
    const cleanTok = (s) => {
      if (!s) return "<leer>";
      let r = s.replace(/\n/g, "↵").replace(/\t/g, "⇥");
      if (r.startsWith(" ")) r = "·" + r.slice(1);
      return r;
    };

    const tabs = [
      ["tab-dec-btn", "view-dec"],
      ["tab-tok-btn", "view-tok"],
      ["tab-att-btn", "view-att"],
      ["tab-code-btn", "view-code"],
    ];
    tabs.forEach(([bid, vid]) => {
      document.getElementById(bid).addEventListener("click", () => {
        tabs.forEach(([b, v]) => {
          document.getElementById(b).classList.toggle("active", b === bid);
          document.getElementById(v).classList.toggle("hidden", v !== vid);
        });
      });
    });

    const decSel = document.getElementById("dec-sel");
    const tokSel = document.getElementById("tok-sel");
    DATA.sentences.forEach((s, idx) => {
      const o1 = document.createElement("option");
      o1.value = idx; o1.textContent = s.label;
      decSel.appendChild(o1);
      const o2 = document.createElement("option");
      o2.value = idx; o2.textContent = s.label;
      tokSel.appendChild(o2);
    });
    decSel.value = String(DATA.sentences.length - 1);
    tokSel.value = "6";

    let currentDist = [];

    function computeDecoding() {
      const s = DATA.sentences[Number(decSel.value)];
      const T = Number(document.getElementById("temp-sl").value);
      const topP = Number(document.getElementById("topp-sl").value);
      document.getElementById("temp-val").textContent = T <= 0.0001 ? "0,00 (Greedy)" : fmt(T, 2);
      document.getElementById("topp-val").textContent = fmt(topP, 2);

      let probs;
      if (T <= 0.0001) {
        let bestIdx = 0;
        for (let i = 1; i < s.top.length; i++) {
          if (s.top[i].l > s.top[bestIdx].l) bestIdx = i;
        }
        probs = s.top.map((_, i) => (i === bestIdx ? 1.0 : 0.0));
      } else {
        const topLogits = s.top.map(x => x.l);
        const scTop = topLogits.map(l => l / T);
        const scTail = s.tail_logit / T;
        const m = Math.max(...scTop, scTail);
        const eTop = scTop.map(v => Math.exp(v - m));
        const eTail = (s.m_tail || 500) * Math.exp(scTail - m);
        const sumE = eTop.reduce((a, b) => a + b, 0) + eTail;
        probs = eTop.map(e => e / sumE);
      }

      const items = s.top.map((x, i) => ({ t: x.t, p: probs[i] }));
      items.sort((a, b) => b.p - a.p);

      let cum = 0;
      let keptCount = 0;
      const marked = items.map((it, i) => {
        const keep = T <= 0.0001 ? (i === 0) : ((i === 0) || (cum < topP));
        cum += it.p;
        if (keep) keptCount += 1;
        return { ...it, keep };
      });
      currentDist = marked.filter(x => x.keep);

      document.getElementById("dec-prompt").innerHTML =
        `<strong>Prompt:</strong> „${s.prompt} <span style="color:#2c7a6b;font-weight:700;">[?]</span>“ &nbsp;<span style="color:#64748b;">(Erwartet: ${s.expected})</span>`;
      document.getElementById("m-top1").textContent = fmt(marked[0].p * 100, 1) + " %";
      document.getElementById("m-kept").textContent = keptCount + " / " + marked.length;

      const maxShow = isEmbed ? 8 : 9;
      const barsEl = document.getElementById("dec-bars");
      barsEl.innerHTML = "";
      marked.slice(0, maxShow).forEach((it, idx) => {
        const pct = it.p * 100;
        const row = document.createElement("div");
        row.className = "bar-row";
        const cls = !it.keep ? "pruned" : (idx === 0 ? "top1" : "kept");
        row.innerHTML = `
          <div class="tok-lbl" title="${cleanTok(it.t)}">${cleanTok(it.t)}</div>
          <div class="bar-track"><div class="bar-fill ${cls}" style="width:${Math.min(100, pct).toFixed(1)}%"></div></div>
          <div class="pct ${it.keep ? "" : "pruned"}">${fmt(pct, 1)} %</div>`;
        barsEl.appendChild(row);
      });
    }

    decSel.addEventListener("change", computeDecoding);
    document.getElementById("temp-sl").addEventListener("input", computeDecoding);
    document.getElementById("topp-sl").addEventListener("input", computeDecoding);
    document.querySelectorAll(".mini-btn").forEach(btn => {
      btn.addEventListener("click", () => {
        document.getElementById("temp-sl").value = btn.dataset.t;
        document.getElementById("topp-sl").value = btn.dataset.p;
        computeDecoding();
      });
    });
    document.getElementById("draw-btn").addEventListener("click", () => {
      const total = currentDist.reduce((a, b) => a + b.p, 0);
      let r = Math.random() * total;
      let chosen = currentDist[0];
      for (const it of currentDist) {
        r -= it.p;
        if (r <= 0) { chosen = it; break; }
      }
      document.getElementById("sample-out").innerHTML =
        `Gezogenes Token: <strong style="color:#2c7a6b;font-family:monospace;">${cleanTok(chosen.t)}</strong> (Wahrscheinlichkeit: <strong>${fmt(chosen.p * 100, 1)} %</strong>)`;
    });

    function renderTokenizer() {
      const s = DATA.sentences[Number(tokSel.value)];
      const ratio = (s.gpt2_n / Math.max(1, s.qwen3_n)).toFixed(1).replace(".", ",");
      document.getElementById("tok-g2-badge").textContent = `${s.gpt2_n} Tokens`;
      document.getElementById("tok-q3-badge").textContent = `${s.qwen3_n} Tokens (${ratio}× kompakter)`;
      const fill = (elId, arr) => {
        const el = document.getElementById(elId);
        el.innerHTML = "";
        arr.forEach((tok, i) => {
          const sp = document.createElement("span");
          sp.className = "chip";
          sp.style.background = CHIP_BG[i % CHIP_BG.length];
          sp.textContent = cleanTok(tok);
          el.appendChild(sp);
        });
      };
      fill("tok-g2-chips", s.gpt2_tokens);
      fill("tok-q3-chips", s.qwen3_tokens);
    }
    tokSel.addEventListener("change", renderTokenizer);

    const attSel = document.getElementById("att-sel");
    DATA.probes.forEach((p, idx) => {
      const o = document.createElement("option");
      o.value = idx; o.textContent = p.title;
      attSel.appendChild(o);
    });
    let activeQ = 0;

    function renderAttention() {
      const p = DATA.probes[Number(attSel.value)];
      if (activeQ >= p.tokens.length) activeQ = p.tokens.length - 1;
      const qWrap = document.getElementById("att-q-chips");
      qWrap.innerHTML = "";
      p.tokens.forEach((tok, i) => {
        const sp = document.createElement("span");
        sp.className = "chip clickable" + (i === activeQ ? " active-q" : "");
        sp.style.background = i === activeQ ? "" : "#ffffff";
        sp.textContent = `${i}: ${cleanTok(tok)}`;
        sp.addEventListener("click", () => { activeQ = i; renderAttention(); });
        qWrap.appendChild(sp);
      });

      const weights = p.mat[activeQ];
      document.getElementById("att-meta").innerHTML =
        `<strong>Qwen3-0.6B-Base</strong> · Schicht <strong>${p.layer}</strong>, Kopf <strong>${p.head}</strong> (Query #${activeQ}: <code>${cleanTok(p.tokens[activeQ])}</code>)`;
      document.getElementById("att-head").innerHTML =
        `<strong>Wohin schaut „${cleanTok(p.tokens[activeQ])}“?</strong> Stärkste Vorgänger-Tokens (Key):`;

      const ranked = weights.slice(0, activeQ + 1)
        .map((w, j) => ({ j, tok: p.tokens[j], w }))
        .sort((a, b) => b.w - a.w);
      const maxShow = isEmbed ? 7 : 8;
      const bars = document.getElementById("att-bars");
      bars.innerHTML = "";
      ranked.slice(0, maxShow).forEach((it, idx) => {
        const pct = it.w * 100;
        const row = document.createElement("div");
        row.className = "bar-row";
        row.innerHTML = `
          <div class="tok-lbl">#${it.j} ${cleanTok(it.tok)}</div>
          <div class="bar-track"><div class="bar-fill ${idx === 0 ? "top1" : "kept"}" style="width:${Math.min(100, pct).toFixed(1)}%"></div></div>
          <div class="pct">${fmt(pct, 1)} %</div>`;
        bars.appendChild(row);
      });
    }
    attSel.addEventListener("change", () => {
      const p = DATA.probes[Number(attSel.value)];
      activeQ = p.tokens.length - 1;
      renderAttention();
    });

    computeDecoding();
    renderTokenizer();
    activeQ = DATA.probes[0].tokens.length - 1;
    renderAttention();
  </script>
</body>
</html>
"""

MARIMO_SOURCE = '''import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import marimo as mo
    import numpy as np

    DATA = json.loads(__PAYLOAD_JSON_STR__)
    return DATA, mo, np


@app.cell
def _(mo):
    mo.md(
        """
        # Transformer-, Tokenizer- & Decoding-Explorer (`Qwen3-0.6B-Base`, Vorlesung 10)
        Erkunden Sie die realen, aus `Qwen/Qwen3-0.6B-Base` exportierten Logits, Token-Zerlegungen
        und kausal maskierten Self-Attention-Matrizen aller 8 Testsätze (inkl. Greedy Decoding bei $T = 0{,}00$).
        """
    )
    return


@app.cell
def _(DATA, mo):
    sent_labels = {s["label"]: i for i, s in enumerate(DATA["sentences"])}
    probe_labels = {p["title"]: i for i, p in enumerate(DATA["probes"])}

    dec_sel = mo.ui.dropdown(
        options=sent_labels,
        value=DATA["sentences"][-1]["label"],
        label="Testsatz (Decoding)",
    )
    temp_sl = mo.ui.slider(0.00, 2.00, step=0.05, value=1.00, label="Temperatur T (0,00 = Greedy)")
    topp_sl = mo.ui.slider(0.10, 1.00, step=0.05, value=0.85, label="Top-p (Nucleus)")

    tok_sel = mo.ui.dropdown(
        options=sent_labels,
        value=DATA["sentences"][6]["label"],
        label="Testsatz (Tokenizer-Vergleich)",
    )
    att_sel = mo.ui.dropdown(
        options=probe_labels,
        value=DATA["probes"][0]["title"],
        label="Beispielsatz (Self-Attention)",
    )
    return att_sel, dec_sel, temp_sl, tok_sel, topp_sl


@app.cell
def _(DATA, att_sel, mo):
    probe = DATA["probes"][att_sel.value]
    q_slider = mo.ui.slider(
        0,
        len(probe["tokens"]) - 1,
        step=1,
        value=len(probe["tokens"]) - 1,
        label="Anfrage-Token (Query-Position)",
    )
    return probe, q_slider


@app.cell
def _(DATA, att_sel, dec_sel, mo, np, probe, q_slider, temp_sl, tok_sel, topp_sl):
    def clean_tok(s: str) -> str:
        if not s:
            return "<leer>"
        r = s.replace("\\n", "↵").replace("\\t", "⇥")
        return ("·" + r[1:]) if r.startswith(" ") else r

    # Tab 1: Decoding (exact Greedy at T = 0.00)
    s_dec = DATA["sentences"][dec_sel.value]
    T = float(temp_sl.value)
    top_p = float(topp_sl.value)
    logits = np.array([x["l"] for x in s_dec["top"]], dtype=float)
    if T <= 1e-4:
        probs = np.zeros_like(logits)
        probs[int(np.argmax(logits))] = 1.0
        mode_lbl = "0,00 (Greedy)"
    else:
        sc_top = logits / T
        sc_tail = float(s_dec["tail_logit"]) / T
        mx = max(float(np.max(sc_top)), sc_tail)
        e_top = np.exp(sc_top - mx)
        e_tail = int(s_dec.get("m_tail", 500)) * np.exp(sc_tail - mx)
        probs = e_top / (np.sum(e_top) + e_tail)
        mode_lbl = f"{T:.2f}".replace(".", ",")

    order = np.argsort(-probs)
    cum = 0.0
    dec_rows = []
    for rank, idx in enumerate(order[:9]):
        p = float(probs[idx])
        keep = (rank == 0) if T <= 1e-4 else ((rank == 0) or (cum < top_p))
        cum += p
        p_str = f"{p * 100:5.1f} %".replace(".", ",")
        dec_rows.append(f"| `{clean_tok(s_dec['top'][idx]['t'])}` | {p_str} | {'Aktiv' if keep else 'Abgeschnitten'} |")

    tab1 = mo.vstack([
        mo.hstack([dec_sel, temp_sl, topp_sl]),
        mo.md(
            f"**Prompt:** „{s_dec['prompt']} **[?]**“ *(Erwartet: {s_dec['expected']} · T = {mode_lbl}, Top-p = {top_p:.2f})*\\n\\n"
            + "| Token | Wahrscheinlichkeit | Top-p Status |\\n|---|---:|---|\\n"
            + "\\n".join(dec_rows)
        ),
    ])

    # Tab 2: Tokenizer comparison
    s_tok = DATA["sentences"][tok_sel.value]
    ratio = f"{s_tok['gpt2_n'] / max(1, s_tok['qwen3_n']):.1f}".replace(".", ",")
    g2_chips = " ".join(f"`{clean_tok(t)}`" for t in s_tok["gpt2_tokens"])
    q3_chips = " ".join(f"`{clean_tok(t)}`" for t in s_tok["qwen3_tokens"])
    tab2 = mo.vstack([
        tok_sel,
        mo.md(
            f"**GPT-2 (50.257 Vokabular, {s_tok['gpt2_n']} Tokens):**\\n{g2_chips}\\n\\n"
            f"**Qwen3 (151.936 Vokabular, {s_tok['qwen3_n']} Tokens, {ratio}× kompakter):**\\n{q3_chips}"
        ),
    ])

    # Tab 3: Self-Attention
    q_idx = int(q_slider.value)
    weights = probe["mat"][q_idx][: q_idx + 1]
    ranked = sorted(enumerate(weights), key=lambda kv: -kv[1])[:8]
    att_rows = [
        f"| #{j} `{clean_tok(probe['tokens'][j])}` | {f'{w * 100:5.1f} %'.replace('.', ',')} |"
        for j, w in ranked
    ]
    tab3 = mo.vstack([
        mo.hstack([att_sel, q_slider]),
        mo.md(
            f"**Qwen3-0.6B-Base · Schicht {probe['layer']}, Kopf {probe['head']}** — "
            f"Anfrage-Token #{q_idx}: `{clean_tok(probe['tokens'][q_idx])}` *(nachfolgende Tokens ausmaskiert)*\\n\\n"
            + "| Schlüssel-Token (Key) | Attention-Gewicht |\\n|---|---:|\\n"
            + "\\n".join(att_rows)
        ),
    ])

    mo.ui.tabs({
        "1. Next-Token, Temperatur & Top-p": tab1,
        "2. BPE-Tokenizer (GPT-2 vs. Qwen3)": tab2,
        "3. Self-Attention": tab3,
    })
    return


if __name__ == "__main__":
    app.run()
'''


def main() -> None:
    raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    compact = build_compact_payload(raw)
    payload_js = json.dumps(compact, ensure_ascii=False, separators=(",", ":"))
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", payload_js)

    for target in (WEB_OUT, SLIDE_OUT):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(html, encoding="utf-8")
        print(f"Wrote {target} ({len(html)/1024:.1f} KB)")

    py_src = MARIMO_SOURCE.replace("__PAYLOAD_JSON_STR__", repr(payload_js))
    MARIMO_PY.parent.mkdir(parents=True, exist_ok=True)
    MARIMO_PY.write_text(py_src, encoding="utf-8")
    print(f"Wrote {MARIMO_PY} ({len(py_src)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
