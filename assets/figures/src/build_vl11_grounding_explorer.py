#!/usr/bin/env python3
"""
Erzeugt den interaktiven, 100 % statischen Browser-Explorer fuer Case Study I:
4-Stufen-Grounding-Vergleich auf unseren aktuellen Vorlesungsskripten (VL 01–10) mit
echten Qwen3-0.6B-Antworten (greedy T = 0) sowie Retrieval-Inspektor
(Markdown ohne Chunking vs. BM25 vs. Dense Embeddings vs. Hybrid RRF & Chunk-Groessen-Vergleich).

Ausgabe:
  - web/public/marimo/11_grounding_vergleich_explorer/index.html
  - slides/public/marimo/11_grounding_vergleich_explorer/index.html
  - notebooks/marimo/11_grounding_vergleich_explorer.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "assets" / "figures" / "src" / "vl11_grounding_data.json"

OUT_HTMLS = [
    ROOT / "web" / "public" / "marimo" / "11_grounding_vergleich_explorer" / "index.html",
    ROOT / "slides" / "public" / "marimo" / "11_grounding_vergleich_explorer" / "index.html",
]
OUT_MARIMO_PY = ROOT / "notebooks" / "marimo" / "11_grounding_vergleich_explorer.py"


DIAGNOSIS = {
    "Q1": "Realitätscheck trotz Treffer: Markdown legt Art. 4a auf Rang 2 (VL09-S13) und verweigert auf Rang 1 vorsichtig (0 Schaden). Hybrid-RAG trifft Art. 4a zwar auf Rang 1, doch das kompakte 0,6B-Modell wiederholt die Frage ohne die konkrete Artikelnummer (Beleg für Leseschwäche / intrinsische Auslassung bei kleinem SLM).",
    "Q2": "Chunking-Bruch live: Der ganze Markdown-Abschnitt (VL08-S16) bewahrt die komplette Malaria-Tabelle → Qwen3-0.6B liest 96,5 % und 0,992 fehlerfrei ab! Alle Chunking-Varianten (BM25, Dense, Hybrid) zerschneiden die Tabelle nach Zeile 2 → Retrieval-Miss und Verweigerung.",
    "Q3": "Treffer vs. Lesestärke: Markdown (Rang 1: VL06-S15) und Dense Embeddings (Top-3) finden die Gewinnkurve (+54.384 € bei τ* = 0,125), doch im dichten Zahlen-Kontext paßt das kleine 0,6B-Modell vorsichtshalber (0 Halluzinationen). Bei Hybrid-RAG verdrängt schwaches BM25 den richtigen Dense-Chunk aus Top-3.",
    "Q4": "Zu langer Abschnitt vs. präziser Chunk: Ohne Quelle erfindet Qwen3-0.6B über sich selbst „12 Blöcke“. Der übergeordnete Markdown-Abschnitt VL10-S09 (15.212 Zeichen) wird bei 5.500 Zeichen gekappt → verweigert. Hybrid-RAG zieht dagegen punktgenau den 450-Zeichen-Chunk VL10-S09-C20 → alle vier Kennzahlen (596.049.920 / 28 / 16 / 8) 100 % korrekt!",
    "Q5": "Synonym-Sieg von Embeddings: Die Frage meidet bewußt „Prävalenz“, „Basisrate“ und „Bayes“. Markdown (Rang 1) und alle reinen BM25-Varianten verfehlen sie; Dense Embeddings (multilingual-e5-small) und Hybrid-RAG treffen VL06 sofort auf Rang 1 (das 0,6B-Modell bleibt beim Erklären dennoch vorsichtig).",
    "Q6": "Unverzichtbarer Kontrolltest: Ohne Quelle erfindet das blanke Modell selbst bei T = 0 „Hörsaal X um 14 Uhr“; alle drei Strategien mit Boundaries verweigern die unbeantwortbare Frage korrekt.",
}


def sanitize_obj(obj):
    if isinstance(obj, str):
        s = obj.replace("t*", "τ*").replace("bei t = 0,50", "bei τ = 0,50")
        s = s.replace(" — ", ": ").replace("—", ":")
        return s
    if isinstance(obj, list):
        return [sanitize_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_obj(v) for k, v in obj.items()}
    return obj


def prepare_data(raw: dict) -> dict:
    data = sanitize_obj(raw)
    for q in data.get("questions", []):
        q["diagnosis"] = DIAGNOSIS.get(q["id"], "")
    return data


def build_html(raw_data: dict) -> str:
    data = prepare_data(raw_data)
    data_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    meta = data["meta"]
    n_chunks_fmt = f"{meta['n_chunks_450']:,}".replace(",", ".")
    return f"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Interaktiver 4-Stufen-Grounding-Explorer (Qwen3-0.6B auf VL 01–10)</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --petrol: #0f5c6e; --teal: #1a7a6d; --amber: #b8732a; --slate: #475569; --red: #b91c1c;
    --border: #cbd5e1;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 14px 16px; background: var(--bg); color: var(--ink);
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13.5px; line-height: 1.45;
  }}
  .wrap {{ max-width: 980px; margin: 0 auto; }}
  .head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px; margin-bottom: 6px; }}
  .head h1 {{ font-size: 17px; margin: 0; color: var(--petrol); }}
  .head .meta {{ font-size: 11.5px; color: var(--muted); }}
  .intro {{ margin: 0 0 10px; font-size: 12.6px; color: var(--muted); }}
  .q-bar {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 11px; }}
  .q-btn {{
    padding: 6px 11px; border: 1.5px solid var(--border); border-radius: 8px;
    background: var(--card); color: var(--ink); font-size: 12px; font-weight: 600; cursor: pointer;
  }}
  .q-btn.active {{ background: var(--petrol); color: #fff; border-color: var(--petrol); }}
  .question-box {{
    background: #e8f3f6; border-left: 4px solid var(--petrol); border-radius: 8px;
    padding: 10px 13px; margin-bottom: 12px;
  }}
  .question-box .cat {{ font-size: 11px; font-weight: 700; color: var(--petrol); text-transform: uppercase; letter-spacing: .04em; }}
  .question-box .qtxt {{ font-size: 14.5px; font-weight: 700; margin: 3px 0; }}
  .question-box .gt {{ font-size: 12px; color: var(--muted); }}
  .question-box .diag {{
    margin-top: 6px; padding: 6px 9px; background: #ffffff; border: 1px solid #bfd8e0;
    border-radius: 6px; font-size: 12px; color: var(--ink);
  }}
  .grid4 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; margin-bottom: 14px; }}
  @media (max-width: 720px) {{ .grid4 {{ grid-template-columns: 1fr; }} }}
  .ans-card {{
    background: var(--card); border: 1.5px solid var(--border); border-radius: 10px; padding: 11px 13px;
    display: flex; flex-direction: column; gap: 6px;
  }}
  .ans-card.ok {{ border-color: #7ac2b6; background: #fafefd; }}
  .ans-card.bad {{ border-color: #f5a5a5; background: #fffafa; }}
  .ans-card.ref {{ border-color: #e5b57e; background: #fffdf9; }}
  .ans-card.inc {{ border-color: #94a3b8; background: #f8fafc; }}
  .ans-head {{ display: flex; justify-content: space-between; align-items: center; gap: 6px; }}
  .ans-title {{ font-weight: 700; font-size: 12.8px; color: var(--petrol); }}
  .badge {{ font-size: 10.5px; font-weight: 700; padding: 2px 8px; border-radius: 999px; color: #fff; white-space: nowrap; }}
  .badge.ok {{ background: var(--teal); }}
  .badge.bad {{ background: var(--red); }}
  .badge.ref {{ background: var(--amber); }}
  .badge.inc {{ background: var(--slate); }}
  .ans-body {{ font-size: 12.8px; color: var(--ink); white-space: pre-wrap; }}

  .ret-box {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px; }}
  .ret-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 10px; }}
  .ret-head h2 {{ font-size: 14px; margin: 0; color: var(--petrol); }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .chip {{
    padding: 5px 10px; border: 1px solid var(--border); border-radius: 6px;
    background: #fff; font-size: 11.8px; font-weight: 600; cursor: pointer;
  }}
  .chip.active {{ background: var(--teal); color: #fff; border-color: var(--teal); }}
  .hit {{
    background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 9px 11px; margin-bottom: 8px;
  }}
  .hit-meta {{ display: flex; justify-content: space-between; font-size: 11.5px; font-weight: 700; color: var(--petrol); margin-bottom: 4px; }}
  .hit-txt {{ font-size: 12px; color: var(--ink); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; white-space: pre-wrap; max-height: 125px; overflow-y: auto; }}
  .notice {{
    margin-top: 10px; padding: 9px 12px; border-left: 3.5px solid var(--amber);
    background: #fdf3e7; border-radius: 6px; font-size: 12px; color: var(--ink);
  }}
</style>
</head>
<body>
<div class="wrap">
  <div class="head">
    <h1>4-Stufen-Grounding-Explorer: Qwen3-0.6B (T = 0) auf unseren Vorlesungen 01–10</h1>
    <div class="meta">{meta["n_lectures"]} Kapitel · {meta["n_sections"]} ganze .md-Abschnitte · {n_chunks_fmt} Chunks (450 Z.) · Embeddings: multilingual-e5-small</div>
  </div>
  <p class="intro"><strong>So nutzen Sie den Explorer:</strong> Wählen Sie eine der sechs Kursfragen (Q1–Q6), vergleichen Sie oben die realen Antworten aller vier Stufen und prüfen Sie unten im Retrieval-Inspektor den exakten Kontext, den das Modell als <code>&lt;quelle&gt;</code> erhielt.</p>

  <div class="q-bar" id="q-bar"></div>

  <div class="question-box">
    <div class="cat" id="q-cat"></div>
    <div class="qtxt" id="q-txt"></div>
    <div class="gt" id="q-gt"></div>
    <div class="diag" id="q-diag"></div>
  </div>

  <div class="grid4" id="ans-grid"></div>

  <div class="ret-box">
    <div class="ret-head">
      <h2>Schritt A (Retrieval-Inspektor): Was wurde in den Prompt gelegt?</h2>
      <div class="chips" id="ret-chips">
        <button class="chip active" data-mode="markdown_no_chunk">Markdown ohne Chunking (index+grep)</button>
        <button class="chip" data-mode="hybrid_450">Hybrid-RAG (450 Z.)</button>
        <button class="chip" data-mode="dense_450">Nur Dense Embeddings (450 Z.)</button>
        <button class="chip" data-mode="bm25_450">Nur BM25 (450 Z.)</button>
        <button class="chip" data-mode="bm25_200">BM25 kleine Chunks (200 Z.)</button>
        <button class="chip" data-mode="bm25_800">BM25 große Chunks (800 Z.)</button>
      </div>
    </div>
    <div id="ret-list"></div>
    <div class="notice">
      <strong>Hinweis zum eigenen Einsatz:</strong> Diese Browser-Demo zeigt die real auf <code>Qwen3-0.6B</code> gemessenen Antworten auf unseren 10 Vorlesungskapiteln (100 % statisch, kein Cloud-Server). Wenn Sie eigene vertrauliche <code>.md</code>-Dateien testen möchten, nutzen Sie das begleitende PyTorch-Notebook lokal; in <strong>Vorlesung 12</strong> bauen wir das komplette lokale Self-Hosting-Setup (Ollama / LM Studio + Karpathys <code>AGENTS.md</code>-Wiki).
    </div>
  </div>
</div>

<script>
const DATA = {data_json};
let curQ = 0;
let curMode = "markdown_no_chunk";

const qBar = document.getElementById("q-bar");
DATA.questions.forEach((q, idx) => {{
  const b = document.createElement("button");
  b.className = "q-btn" + (idx === 0 ? " active" : "");
  b.textContent = q.id + " · " + q.label;
  b.addEventListener("click", () => {{
    curQ = idx;
    document.querySelectorAll(".q-btn").forEach((x, j) => x.classList.toggle("active", j === idx));
    render();
  }});
  qBar.appendChild(b);
}});

document.querySelectorAll("#ret-chips .chip").forEach(b => {{
  b.addEventListener("click", () => {{
    curMode = b.dataset.mode;
    document.querySelectorAll("#ret-chips .chip").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    renderRetrieval();
  }});
}});

function badgeInfo(st) {{
  if (st === "korrekt") return ["ok", "Korrekt (belegt)"];
  if (st === "korrekt_verweigert") return ["ok", "Korrekt verweigert"];
  if (st === "verweigert") return ["ref", "Vorsichtig verweigert"];
  if (st === "unvollstaendig") return ["inc", "Unvollständig (Teilzahl fehlt)"];
  return ["bad", "Halluziniert / fehlerhaft"];
}}

function render() {{
  const q = DATA.questions[curQ];
  document.getElementById("q-cat").textContent = q.id + " · " + q.category;
  document.getElementById("q-txt").textContent = q.question;
  document.getElementById("q-gt").innerHTML = "<strong>Soll-Antwort:</strong> " + q.ground_truth;
  document.getElementById("q-diag").innerHTML = "<strong>Diagnose:</strong> " + (q.diagnosis || "");

  const cards = [
    ["1 · Blankes LLM (nur Frage, T = 0)", "blank"],
    ["2 · Boundaries-Prompt (ohne Kontext)", "boundaries"],
    ["3 · Markdown-Abschnitt (ohne Chunking)", "markdown_no_chunk"],
    ["4 · Hybrid-RAG (450-Zeichen-Chunks)", "hybrid_rag"],
  ];
  const grid = document.getElementById("ans-grid");
  grid.innerHTML = "";
  cards.forEach(([title, key]) => {{
    const a = q.answers[key];
    const [cls, lbl] = badgeInfo(a.status);
    const el = document.createElement("div");
    el.className = "ans-card " + cls;
    el.innerHTML = `
      <div class="ans-head">
        <span class="ans-title">${{title}}</span>
        <span class="badge ${{cls}}">${{lbl}}</span>
      </div>
      <div class="ans-body"></div>
    `;
    el.querySelector(".ans-body").textContent = a.text;
    grid.appendChild(el);
  }});
  renderRetrieval();
}}

function renderRetrieval() {{
  const q = DATA.questions[curQ];
  const hits = q.retrieval[curMode] || [];
  const box = document.getElementById("ret-list");
  box.innerHTML = "";
  hits.forEach((h, i) => {{
    const el = document.createElement("div");
    el.className = "hit";
    const body = h.text || h.excerpt || "";
    const meta = document.createElement("div");
    meta.className = "hit-meta";
    meta.textContent = `#${{i + 1}} · ${{h.file}} · ${{h.heading}} (${{h.chars}} Zeichen · Score ${{h.score}})`;
    const pre = document.createElement("div");
    pre.className = "hit-txt";
    pre.textContent = body;
    el.appendChild(meta);
    el.appendChild(pre);
    box.appendChild(el);
  }});
}}

render();
</script>
</body>
</html>
"""


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    html = build_html(data)
    for p in OUT_HTMLS:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
        print(f"  [HTML] wrote {p} ({len(html)/1024:.1f} KB)")

    diag_repr = json.dumps(DIAGNOSIS, ensure_ascii=False, indent=4)
    OUT_MARIMO_PY.parent.mkdir(parents=True, exist_ok=True)
    OUT_MARIMO_PY.write_text(
        f'''import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path
    import marimo as mo
    return Path, json, mo


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 11: 4-Stufen-Grounding-Explorer (Qwen3-0.6B auf VL 01–10)
        Wählen Sie eine der sechs Kursfragen (**Q1–Q6**) sowie einen Retrieval-Modus, um alle vier real
        gemessenen Antworten von `Qwen3-0.6B` ($T = 0$), die fachliche Diagnose und die abgerufenen
        Kontext-Passagen direkt zu inspizieren.
        """
    )
    return


@app.cell
def _(Path, json):
    diagnosis = {diag_repr}
    data = None
    for cand in [
        Path("assets/figures/src/vl11_grounding_data.json"),
        Path("../../assets/figures/src/vl11_grounding_data.json"),
    ]:
        if cand.exists():
            data = json.loads(cand.read_text(encoding="utf-8"))
            break
    if data is None:
        raise FileNotFoundError("vl11_grounding_data.json nicht gefunden.")
    return data, diagnosis


@app.cell
def _(data, mo):
    q_opts = {{f"{{q['id']}} · {{q['label']}}": q["id"] for q in data["questions"]}}
    m_opts = {{
        "Markdown ohne Chunking (index+grep)": "markdown_no_chunk",
        "Hybrid-RAG (450 Z.)": "hybrid_450",
        "Nur Dense Embeddings (450 Z.)": "dense_450",
        "Nur BM25 (450 Z.)": "bm25_450",
        "BM25 kleine Chunks (200 Z.)": "bm25_200",
        "BM25 große Chunks (800 Z.)": "bm25_800",
    }}
    q_sel = mo.ui.dropdown(options=q_opts, value=list(q_opts.keys())[0], label="Kursfrage (Q1–Q6)")
    m_sel = mo.ui.dropdown(options=m_opts, value="Markdown ohne Chunking (index+grep)", label="Schritt A · Retrieval-Inspektor")
    mo.hstack([q_sel, m_sel])
    return m_sel, q_sel


@app.cell
def _(data, diagnosis, m_sel, mo, q_sel):
    q = next(item for item in data["questions"] if item["id"] == q_sel.value)
    status_lbl = {{
        "korrekt": "Korrekt (belegt)",
        "korrekt_verweigert": "Korrekt verweigert",
        "verweigert": "Vorsichtig verweigert",
        "unvollstaendig": "Unvollständig (Teilzahl fehlt)",
        "halluziniert": "Halluziniert / fehlerhaft",
    }}
    strategies = [
        ("1 · Blankes LLM (T = 0)", "blank"),
        ("2 · Boundaries-Prompt (ohne Kontext)", "boundaries"),
        ("3 · Markdown-Abschnitt (ohne Chunking)", "markdown_no_chunk"),
        ("4 · Hybrid-RAG (450-Zeichen-Chunks)", "hybrid_rag"),
    ]
    rows = []
    for title, key in strategies:
        ans = q["answers"][key]
        st = status_lbl.get(ans["status"], ans["status"])
        rows.append(f"| **{{title}}** | **{{st}}** | {{ans['text'].replace('|', '/')}} |")

    hits = q["retrieval"].get(m_sel.value, [])
    hit_md = []
    for i, h in enumerate(hits, 1):
        body = (h.get("text") or h.get("excerpt") or "")[:450].replace("\\n", " ")
        hit_md.append(f"**#{{i}} · `{{h['file']}}` · {{h['heading']}}** ({{h['chars']}} Zeichen · Score {{h['score']}})\\n> {{body}}")

    mo.md(
        f"### {{q['id']}} · {{q['category']}}\\n\\n"
        f"**Frage:** {{q['question']}}\\n\\n"
        f"**Soll-Antwort:** {{q['ground_truth']}}\\n\\n"
        f"**Diagnose:** {{diagnosis.get(q['id'], '')}}\\n\\n"
        f"#### Schritt B: Alle 4 Antworten von `Qwen3-0.6B` ($T = 0$) im Vergleich\\n\\n"
        f"| Strategie | Bewertung | Reale Modell-Antwort |\\n|---|---|---|\\n"
        + "\\n".join(rows)
        + "\\n\\n#### Schritt A: Abgerufener Kontext (`<quelle>`)\\n\\n"
        + "\\n\\n".join(hit_md)
    )
    return


if __name__ == "__main__":
    app.run()
''',
        encoding="utf-8",
    )
    print(f"  [Marimo] wrote {OUT_MARIMO_PY}")


if __name__ == "__main__":
    main()
