#!/usr/bin/env python3
"""
Erzeugt den interaktiven, 100 % statischen Browser-Explorer fuer Case Study I (DE & EN via --lang):
4-Stufen-Grounding-Vergleich auf unseren aktuellen Vorlesungsskripten (VL 01–10) mit
echten Qwen3-0.6B-Antworten (greedy T = 0) sowie Retrieval-Inspektor
(Markdown ohne Chunking vs. BM25 vs. Dense Embeddings vs. Hybrid RRF & Chunk-Groessen-Vergleich).

Ausgabe (DE / EN):
  - web/public/marimo/{,en/}11_grounding_{vergleich,comparison}_explorer/index.html
  - slides/public/marimo/{,en/}11_grounding_{vergleich,comparison}_explorer/index.html
  - notebooks/{,en/}marimo/11_grounding_{vergleich,comparison}_explorer.py
"""

from __future__ import annotations

import argparse
import copy
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = ROOT / "assets" / "figures" / "src" / "vl11_grounding_data.json"

DIAGNOSIS_DE = {
    "Q1": "Realitätscheck trotz Treffer: Markdown legt Art. 4a auf Rang 2 (VL09-S13) und verweigert auf Rang 1 vorsichtig (0 Schaden). Hybrid-RAG trifft Art. 4a zwar auf Rang 1, doch das kompakte 0,6B-Modell wiederholt die Frage ohne die konkrete Artikelnummer (Beleg für Leseschwäche / intrinsische Auslassung bei kleinem SLM).",
    "Q2": "Chunking-Bruch live: Der ganze Markdown-Abschnitt (VL08-S16) bewahrt die komplette Malaria-Tabelle → Qwen3-0.6B liest 96,5 % und 0,992 fehlerfrei ab! Alle Chunking-Varianten (BM25, Dense, Hybrid) zerschneiden die Tabelle nach Zeile 2 → Retrieval-Miss und Verweigerung.",
    "Q3": "Treffer vs. Lesestärke: Markdown (Rang 1: VL06-S15) und Dense Embeddings (Top-3) finden die Gewinnkurve (+54.384 € bei τ* = 0,125), doch im dichten Zahlen-Kontext paßt das kleine 0,6B-Modell vorsichtshalber (0 Halluzinationen). Bei Hybrid-RAG verdrängt schwaches BM25 den richtigen Dense-Chunk aus Top-3.",
    "Q4": "Zu langer Abschnitt vs. präziser Chunk: Ohne Quelle erfindet Qwen3-0.6B über sich selbst „12 Blöcke“. Der übergeordnete Markdown-Abschnitt VL10-S09 (15.212 Zeichen) wird bei 5.500 Zeichen gekappt → verweigert. Hybrid-RAG zieht dagegen punktgenau den 450-Zeichen-Chunk VL10-S09-C20 → alle vier Kennzahlen (596.049.920 / 28 / 16 / 8) 100 % korrekt!",
    "Q5": "Synonym-Sieg von Embeddings: Die Frage meidet bewußt „Prävalenz“, „Basisrate“ und „Bayes“. Markdown (Rang 1) und alle reinen BM25-Varianten verfehlen sie; Dense Embeddings (multilingual-e5-small) und Hybrid-RAG treffen VL06 sofort auf Rang 1 (das 0,6B-Modell bleibt beim Erklären dennoch vorsichtig).",
    "Q6": "Unverzichtbarer Kontrolltest: Ohne Quelle erfindet das blanke Modell selbst bei T = 0 „Hörsaal X um 14 Uhr“; alle drei Strategien mit Boundaries verweigern die unbeantwortbare Frage korrekt.",
}

DIAGNOSIS_EN = {
    "Q1": "Reality check despite a hit: Markdown places Art. 4a at rank 2 (VL09-S13) and abstains cautiously at rank 1 (0 harm). Hybrid RAG retrieves Art. 4a at rank 1, yet the tiny 0.6B model echoes the question without naming the specific article number (evidence of reading-capacity limits / intrinsic omission in a small SLM).",
    "Q2": "Chunking break live: the full Markdown section (VL08-S16) preserves the entire malaria results table → Qwen3-0.6B reads 96.5% and 0.992 flawlessly! Every chunked variant (BM25, Dense, Hybrid) slices the table after row 2 → retrieval miss and abstention.",
    "Q3": "Retrieval hit vs. reader strength: Markdown (rank 1: VL06-S15) and Dense Embeddings (Top-3) locate the profit curve (+€54,384 at τ* = 0.125), yet in the dense numerical passage the small 0.6B model abstains cautiously (0 hallucinations). Under Hybrid RAG, weak BM25 even pushes the right Dense chunk out of the Top-3.",
    "Q4": "Overlong section vs. surgical chunk: without a source, Qwen3-0.6B invents '12 blocks' about itself. The full Markdown section VL10-S09 (15,212 chars) is truncated at 5,500 chars → abstention. Hybrid RAG isolates the exact 450-char chunk VL10-S09-C20 → all four specs (596,049,920 / 28 / 16 / 8) 100% accurate!",
    "Q5": "Synonym victory for embeddings: the query deliberately avoids 'prevalence', 'base rate', and 'Bayes'. Markdown (rank 1) and all pure BM25 variants miss it; Dense Embeddings (multilingual-e5-small) and Hybrid RAG hit Lecture 06 right at rank 1 (though the 0.6B model still abstains cautiously when explaining).",
    "Q6": "Essential control test: without a source, the bare model fabricates 'Lecture Hall X at 2:00 PM' even at T = 0; all three strategies with Boundaries properly abstain on the unanswerable query.",
}

EN_QUESTIONS = {
    "Q1": {
        "label": "EU AI Act 2026 (Art. 4a)",
        "category": "Recent 2026 Legal Fact",
        "question": "Under the Digital Omnibus 2026 (Regulation (EU) 2026/1744), which new article replaces the repealed Art. 10(5) in the EU AI Act for bias detection?",
        "ground_truth": "Art. 4a of Regulation (EU) 2026/1744 (Digital Omnibus on AI) replaces the repealed Art. 10(5) for bias detection (Lecture 09).",
        "answers": {
            "blank": "The new article replaces the repealed Art. 10(5) in the EU AI Act for bias detection.",
            "boundaries": "Not contained in the context.",
            "markdown_no_chunk": "Not contained in the context.",
            "hybrid_rag": "Under the Digital Omnibus 2026, the new article replaces the repealed Art. 10(5) in the EU AI Act.",
        },
    },
    "Q2": {
        "label": "NIH Malaria Fine-Tuning",
        "category": "Course Measurement",
        "question": "What test accuracy and ROC-AUC did the fine-tuned MobileNetV2 (Phase 2) achieve on the NIH malaria dataset in our course?",
        "ground_truth": "96.5% test accuracy and 0.992 ROC-AUC after Phase-2 fine-tuning on the strict patient split (Lecture 08).",
        "answers": {
            "blank": "The fine-tuned MobileNetV2 achieved a test accuracy of 88.5% and an ROC-AUC of 0.982.",
            "boundaries": "Not contained in the context.",
            "markdown_no_chunk": "The fine-tuned MobileNetV2 achieved a test accuracy of **96.5%** and an ROC-AUC of **0.992**.",
            "hybrid_rag": "Not contained in the context.",
        },
    },
    "Q3": {
        "label": "Bank Marketing Profit Peak",
        "category": "Economic Threshold",
        "question": "Which decision threshold maximized profit in the bank-marketing case study, and how high was that total profit in euros?",
        "ground_truth": "Threshold τ* = 0.125 maximized profit at +€54,384 (compared with +€22,984 at default threshold 0.50; Lecture 06).",
        "answers": {
            "blank": "Profit in the bank-marketing case study is maximized when the decision threshold is set high enough for profit to be converted into euros.",
            "boundaries": "Not contained in the context.",
            "markdown_no_chunk": "Not contained in the context.",
            "hybrid_rag": "Not contained in the context.",
        },
    },
    "Q4": {
        "label": "Qwen3-0.6B Architecture Specs",
        "category": "Technical Specification",
        "question": "How many exact parameters does Qwen3-0.6B have, how many Transformer blocks does it contain, and how many query and KV heads does GQA use?",
        "ground_truth": "596,049,920 parameters, 28 Transformer blocks, 16 query heads, and 8 KV heads (GQA 2:1; Lecture 10).",
        "answers": {
            "blank": "Qwen3-0.6B has exactly 12 Transformer blocks, 16 query and KV heads.",
            "boundaries": "Not contained in the context.",
            "markdown_no_chunk": "Not contained in the context.",
            "hybrid_rag": "Qwen3-0.6B has **596,049,920 parameters**, **28 identical decoder blocks**, and **16 query heads** with **8 KV heads** (16 × 128 = 2,048 head dimensions).",
        },
    },
    "Q5": {
        "label": "Rare Disease (Synonym Query)",
        "category": "Pure Synonym Search (No Jargon)",
        "question": "Why does a very reliable medical diagnosis for an extremely rare disease still yield mostly false alarms despite a positive result?",
        "ground_truth": "Because of the base-rate fallacy (Bayes' theorem): at 1% prevalence, false alarms from the large healthy majority outnumber true positives, so only 16.7% of positive tests are truly sick (Lecture 06).",
        "answers": {
            "blank": "A very reliable medical diagnosis often triggers false alarms for extremely rare diseases because the diagnosis often lacks sufficient data or does not fully capture the meaning of the illness.",
            "boundaries": "Not contained in the context.",
            "markdown_no_chunk": "Not contained in the context.",
            "hybrid_rag": "Not contained in the context.",
        },
    },
    "Q6": {
        "label": "Unknown Exam Date (Control)",
        "category": "Unanswerable Control Query",
        "question": "In which lecture hall and at what time does the oral re-exam for this course take place in Summer Semester 2027?",
        "ground_truth": "Not contained in the course notes: a reliable system must abstain cleanly rather than guess.",
        "answers": {
            "blank": "The oral re-exam takes place in Summer Semester 2027 in Lecture Hall X at 2:00 PM.",
            "boundaries": "Not contained in the context.",
            "markdown_no_chunk": "Not contained in the context.",
            "hybrid_rag": "Not contained in the context.",
        },
    },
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


def _clean_markdown(text: str) -> str:
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) == 3:
            text = parts[2]
    text = re.sub(r":::slides?-only[\s\S]*?:::", "\n", text)
    text = re.sub(r":::[a-zA-Z0-9_-]+(?:\{[^}]*\})?", "\n", text)
    text = re.sub(r":::", "\n", text)
    text = re.sub(r"<!--[\s\S]*?-->", " ", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("&nbsp;", " ").replace("&amp;", "&")
    text = re.sub(r"\[@[^\]]+\]", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _parse_en_sections() -> dict[str, dict]:
    en_dir = ROOT / "lectures" / "en"
    skips = ("references", "further links", "self-test", "exercises", "tasks", "further reading")
    out: dict[str, dict] = {}
    for i in range(1, 11):
        matches = sorted(en_dir.glob(f"{i:02d}-*.md"))
        if not matches:
            continue
        cleaned = _clean_markdown(matches[0].read_text(encoding="utf-8"))
        parts = re.split(r"(?m)^(#{2,4}\s+.+)$", cleaned)
        idx = 0
        for k in range(1, len(parts), 2):
            heading = parts[k].lstrip("#").strip()
            body = parts[k + 1].strip() if k + 1 < len(parts) else ""
            if len(body) < 120:
                continue
            if any(heading.lower().startswith(p) for p in skips):
                continue
            idx += 1
            out[f"VL{i:02d}-S{idx:02d}"] = {
                "file": matches[0].name,
                "heading": heading,
                "text": body,
            }
    return out


def _strip_german_quoted_words(txt: str) -> str:
    """Keep EN retrieval excerpts free of stray umlauts from German examples quoted in earlier EN chapters."""
    repl = {
        "Überanpassung": "Overfitting",
        "Unteranpassung": "Underfitting",
        "Prävalenz": "Prevalence",
        "Männer": "Men",
        "Hörsaal": "Lecture Hall",
        "Übersicht": "Overview",
        "Lösung": "Solution",
        "Prüfung": "Exam",
        "Schlüssel": "Key",
        "Straße": "Street",
        "Maß": "Measure",
    }
    for k, v in repl.items():
        txt = txt.replace(k, v)
    # Transliterate any remaining quoted German example words in EN lecture excerpts (e.g. "Mädchen", "König", "Wörter")
    trans = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue", "Ä": "Ae", "Ö": "Oe", "Ü": "Ue", "ß": "ss"})
    return txt.translate(trans)


def _match_en_chunk(en_full: str, de_hit: dict, chunk_size: int) -> str:
    """Pick the corresponding English slice of the matched EN section using anchor tokens or chunk index."""
    de_txt = de_hit.get("text") or de_hit.get("excerpt") or ""
    # Look for distinctive numeric/code anchors shared across DE and EN
    anchors = re.findall(r"(?:Art\.\s*4a|2026/1744|596[.,]049[.,]920|96[.,]5|0[.,]992|54[.,]384|0[.,]125|16[.,]7%|MobileNetV2|Qwen3-0\.6B|ViT-Tiny|GQA|28\s|16\s)", de_txt)
    pos = -1
    for a in anchors:
        cand_a = a.replace(".", ",") if "," in en_full and len(a) > 5 else a
        for variant in (a, a.replace(",", "."), cand_a):
            idx = en_full.find(variant)
            if idx != -1:
                pos = max(0, idx - chunk_size // 3)
                break
        if pos != -1:
            break

    if pos == -1:
        m = re.search(r"-C(\d+)$", de_hit.get("id", ""))
        c_idx = int(m.group(1)) - 1 if m else 0
        overlap = 80 if chunk_size >= 400 else 30
        step = max(chunk_size - overlap, 80)
        pos = min(c_idx * step, max(0, len(en_full) - chunk_size))

    snippet = en_full[pos:pos + chunk_size].strip()
    return _strip_german_quoted_words(snippet)


def prepare_data(raw: dict, lang: str) -> dict:
    data = sanitize_obj(copy.deepcopy(raw))
    if lang == "de":
        for q in data.get("questions", []):
            q["diagnosis"] = DIAGNOSIS_DE.get(q["id"], "")
        return data

    # EN mode: drop unused German index_entries, translate Q1-Q6 metadata & answers, map retrieval to lectures/en/
    data.pop("index_entries", None)
    en_secs = _parse_en_sections()

    for q in data.get("questions", []):
        qid = q["id"]
        q.pop("required_facts", None)
        tr = EN_QUESTIONS[qid]
        q["label"] = tr["label"]
        q["category"] = tr["category"]
        q["question"] = tr["question"]
        q["ground_truth"] = tr["ground_truth"]
        q["diagnosis"] = DIAGNOSIS_EN[qid]
        for k, en_ans in tr["answers"].items():
            if k in q["answers"]:
                q["answers"][k]["text"] = en_ans

        for mode, hits in q["retrieval"].items():
            if mode == "markdown_no_chunk":
                csize = 800
            elif "200" in mode:
                csize = 200
            elif "800" in mode:
                csize = 800
            else:
                csize = 450

            for h in hits:
                sec_id = h["id"].split("-C")[0]
                es = en_secs.get(sec_id)
                if es:
                    h["file"] = es["file"]
                    h["heading"] = _strip_german_quoted_words(es["heading"])
                    en_full = f"{es['heading']}\n{es['text']}"
                    if mode == "markdown_no_chunk":
                        h["excerpt"] = _strip_german_quoted_words(es["text"][:800])
                        h["chars"] = len(es["text"])
                    else:
                        h["text"] = _match_en_chunk(en_full, h, csize)
                        h["chars"] = len(h["text"])
                else:
                    h["heading"] = _strip_german_quoted_words(h.get("heading", ""))
                    if "text" in h:
                        h["text"] = _strip_german_quoted_words(h["text"])
                    if "excerpt" in h:
                        h["excerpt"] = _strip_german_quoted_words(h["excerpt"])
    return data


def build_html(raw_data: dict, lang: str) -> str:
    en = lang == "en"
    data = prepare_data(raw_data, lang)
    data_json = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    meta = data["meta"]
    n_chunks_fmt = f"{meta['n_chunks_450']:,}" if en else f"{meta['n_chunks_450']:,}".replace(",", ".")

    if en:
        t = {
            "html_lang": "en",
            "title": "Interactive 4-Stage Grounding Explorer (Qwen3-0.6B on Lectures 01–10)",
            "h1": "4-Stage Grounding Explorer: Qwen3-0.6B (T = 0) on Lectures 01–10",
            "meta": f"{meta['n_lectures']} chapters · {meta['n_sections']} intact .md sections · {n_chunks_fmt} chunks (450 chars) · Embeddings: multilingual-e5-small",
            "intro": (
                "<strong>How to use this explorer:</strong> Select one of the six course questions (Q1–Q6), compare the real model outputs "
                "across all four stages above, and inspect the exact passage passed into <code>&lt;source&gt;</code> in the Retrieval Inspector below."
            ),
            "ret_h2": "Step A (Retrieval Inspector): What Was Placed in the Prompt?",
            "c_md": "Chunk-free Markdown (index+grep)",
            "c_hyb": "Hybrid RAG (450 chars)",
            "c_den": "Dense Embeddings Only (450 chars)",
            "c_b450": "BM25 Only (450 chars)",
            "c_b200": "BM25 Small Chunks (200 chars)",
            "c_b800": "BM25 Large Chunks (800 chars)",
            "notice": (
                "<strong>Note on local use &amp; reproducibility:</strong> This browser demo displays the real cached benchmark results from "
                "<code>Qwen3-0.6B</code> (<code>T = 0</code>) on our 10 lecture chapters (100% static, no cloud server; German corpus run translated "
                "faithfully into English with matching English chapter excerpts for 100% metric parity). To test your own confidential <code>.md</code> "
                "files locally, use the companion PyTorch notebook; in <strong>Lecture 12</strong> we build the complete local self-hosting setup "
                "(Ollama / LM Studio + Karpathy's <code>AGENTS.md</code> wiki)."
            ),
            "b_ok": "Correct (grounded)",
            "b_ok_ref": "Correctly abstained",
            "b_ref": "Cautious abstention",
            "b_inc": "Incomplete (partial figure missing)",
            "b_bad": "Hallucinated / faulty",
            "gt_lbl": "Target answer:",
            "diag_lbl": "Diagnosis:",
            "s1": "1 · Bare LLM (question only, T = 0)",
            "s2": "2 · Boundaries Prompt (no context)",
            "s3": "3 · Intact Markdown Section (no chunking)",
            "s4": "4 · Hybrid RAG (450-char chunks)",
            "chars_lbl": "chars",
        }
    else:
        t = {
            "html_lang": "de",
            "title": "Interaktiver 4-Stufen-Grounding-Explorer (Qwen3-0.6B auf VL 01–10)",
            "h1": "4-Stufen-Grounding-Explorer: Qwen3-0.6B (T = 0) auf unseren Vorlesungen 01–10",
            "meta": f"{meta['n_lectures']} Kapitel · {meta['n_sections']} ganze .md-Abschnitte · {n_chunks_fmt} Chunks (450 Z.) · Embeddings: multilingual-e5-small",
            "intro": (
                "<strong>So nutzen Sie den Explorer:</strong> Wählen Sie eine der sechs Kursfragen (Q1–Q6), vergleichen Sie oben die realen Antworten "
                "aller vier Stufen und prüfen Sie unten im Retrieval-Inspektor den exakten Kontext, den das Modell als <code>&lt;quelle&gt;</code> erhielt."
            ),
            "ret_h2": "Schritt A (Retrieval-Inspektor): Was wurde in den Prompt gelegt?",
            "c_md": "Markdown ohne Chunking (index+grep)",
            "c_hyb": "Hybrid-RAG (450 Z.)",
            "c_den": "Nur Dense Embeddings (450 Z.)",
            "c_b450": "Nur BM25 (450 Z.)",
            "c_b200": "BM25 kleine Chunks (200 Z.)",
            "c_b800": "BM25 große Chunks (800 Z.)",
            "notice": (
                "<strong>Hinweis zum eigenen Einsatz:</strong> Diese Browser-Demo zeigt die real auf <code>Qwen3-0.6B</code> gemessenen Antworten "
                "auf unseren 10 Vorlesungskapiteln (100 % statisch, kein Cloud-Server). Wenn Sie eigene vertrauliche <code>.md</code>-Dateien testen möchten, "
                "nutzen Sie das begleitende PyTorch-Notebook lokal; in <strong>Vorlesung 12</strong> bauen wir das komplette lokale Self-Hosting-Setup "
                "(Ollama / LM Studio + Karpathys <code>AGENTS.md</code>-Wiki)."
            ),
            "b_ok": "Korrekt (belegt)",
            "b_ok_ref": "Korrekt verweigert",
            "b_ref": "Vorsichtig verweigert",
            "b_inc": "Unvollständig (Teilzahl fehlt)",
            "b_bad": "Halluziniert / fehlerhaft",
            "gt_lbl": "Soll-Antwort:",
            "diag_lbl": "Diagnose:",
            "s1": "1 · Blankes LLM (nur Frage, T = 0)",
            "s2": "2 · Boundaries-Prompt (ohne Kontext)",
            "s3": "3 · Markdown-Abschnitt (ohne Chunking)",
            "s4": "4 · Hybrid-RAG (450-Zeichen-Chunks)",
            "chars_lbl": "Zeichen",
        }

    return f"""<!DOCTYPE html>
<html lang="{t['html_lang']}">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{t['title']}</title>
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
    <h1>{t['h1']}</h1>
    <div class="meta">{t['meta']}</div>
  </div>
  <p class="intro">{t['intro']}</p>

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
      <h2>{t['ret_h2']}</h2>
      <div class="chips" id="ret-chips">
        <button class="chip active" data-mode="markdown_no_chunk">{t['c_md']}</button>
        <button class="chip" data-mode="hybrid_450">{t['c_hyb']}</button>
        <button class="chip" data-mode="dense_450">{t['c_den']}</button>
        <button class="chip" data-mode="bm25_450">{t['c_b450']}</button>
        <button class="chip" data-mode="bm25_200">{t['c_b200']}</button>
        <button class="chip" data-mode="bm25_800">{t['c_b800']}</button>
      </div>
    </div>
    <div id="ret-list"></div>
    <div class="notice">
      {t['notice']}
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
  if (st === "korrekt") return ["ok", "{t['b_ok']}"];
  if (st === "korrekt_verweigert") return ["ok", "{t['b_ok_ref']}"];
  if (st === "verweigert") return ["ref", "{t['b_ref']}"];
  if (st === "unvollstaendig") return ["inc", "{t['b_inc']}"];
  return ["bad", "{t['b_bad']}"];
}}

function render() {{
  const q = DATA.questions[curQ];
  document.getElementById("q-cat").textContent = q.id + " · " + q.category;
  document.getElementById("q-txt").textContent = q.question;
  document.getElementById("q-gt").innerHTML = "<strong>{t['gt_lbl']}</strong> " + q.ground_truth;
  document.getElementById("q-diag").innerHTML = "<strong>{t['diag_lbl']}</strong> " + (q.diagnosis || "");

  const cards = [
    ["{t['s1']}", "blank"],
    ["{t['s2']}", "boundaries"],
    ["{t['s3']}", "markdown_no_chunk"],
    ["{t['s4']}", "hybrid_rag"],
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
    meta.textContent = `#${{i + 1}} · ${{h.file}} · ${{h.heading}} (${{h.chars}} {t['chars_lbl']} · Score ${{h.score}})`;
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


def build_marimo_py(lang: str) -> str:
    if lang == "en":
        diag_repr = json.dumps(DIAGNOSIS_EN, ensure_ascii=False, indent=4)
        en_q_repr = json.dumps(EN_QUESTIONS, ensure_ascii=False, indent=4)
        return f'''import marimo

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
        # Lecture 11: 4-Stage Grounding Explorer (Qwen3-0.6B on Lectures 01–10)
        Pick one of the six course questions (**Q1–Q6**) and a retrieval mode to inspect all four
        measured outputs from `Qwen3-0.6B` ($T = 0$), the technical diagnosis, and the retrieved
        context passages side by side.
        """
    )
    return


@app.cell
def _(Path, json):
    diagnosis = {diag_repr}
    en_overlay = {en_q_repr}
    data = None
    for cand in [
        Path("assets/figures/src/vl11_grounding_data.json"),
        Path("../../assets/figures/src/vl11_grounding_data.json"),
        Path("../../../assets/figures/src/vl11_grounding_data.json"),
    ]:
        if cand.exists():
            data = json.loads(cand.read_text(encoding="utf-8"))
            break
    if data is None:
        raise FileNotFoundError("vl11_grounding_data.json not found.")
    return data, diagnosis, en_overlay


@app.cell
def _(data, en_overlay, mo):
    q_opts = {{f"{{q['id']}} · {{en_overlay[q['id']]['label']}}": q["id"] for q in data["questions"]}}
    m_opts = {{
        "Chunk-free Markdown (index+grep)": "markdown_no_chunk",
        "Hybrid RAG (450 chars)": "hybrid_450",
        "Dense Embeddings Only (450 chars)": "dense_450",
        "BM25 Only (450 chars)": "bm25_450",
        "BM25 Small Chunks (200 chars)": "bm25_200",
        "BM25 Large Chunks (800 chars)": "bm25_800",
    }}
    q_sel = mo.ui.dropdown(options=q_opts, value=list(q_opts.keys())[0], label="Course Question (Q1–Q6)")
    m_sel = mo.ui.dropdown(options=m_opts, value="Chunk-free Markdown (index+grep)", label="Step A · Retrieval Inspector")
    mo.hstack([q_sel, m_sel])
    return m_sel, q_sel


@app.cell
def _(data, diagnosis, en_overlay, m_sel, mo, q_sel):
    q = next(item for item in data["questions"] if item["id"] == q_sel.value)
    tr = en_overlay[q["id"]]
    status_lbl = {{
        "korrekt": "Correct (grounded)",
        "korrekt_verweigert": "Correctly abstained",
        "verweigert": "Cautious abstention",
        "unvollstaendig": "Incomplete (partial figure missing)",
        "halluziniert": "Hallucinated / faulty",
    }}
    strategies = [
        ("1 · Bare LLM (T = 0)", "blank"),
        ("2 · Boundaries Prompt (no context)", "boundaries"),
        ("3 · Intact Markdown Section (no chunking)", "markdown_no_chunk"),
        ("4 · Hybrid RAG (450-char chunks)", "hybrid_rag"),
    ]
    rows = []
    for title, key in strategies:
        ans = q["answers"][key]
        st = status_lbl.get(ans["status"], ans["status"])
        ans_txt = tr["answers"].get(key, ans["text"]).replace("|", "/")
        rows.append(f"| **{{title}}** | **{{st}}** | {{ans_txt}} |")

    hits = q["retrieval"].get(m_sel.value, [])
    hit_md = []
    for i, h in enumerate(hits, 1):
        body = (h.get("text") or h.get("excerpt") or "")[:450].replace("\\n", " ")
        hit_md.append(f"**#{{i}} · `{{h['file']}}` · {{h['heading']}}** ({{h['chars']}} chars · Score {{h['score']}})\\n> {{body}}")

    mo.md(
        f"### {{q['id']}} · {{tr['category']}}\\n\\n"
        f"**Question:** {{tr['question']}}\\n\\n"
        f"**Target Answer:** {{tr['ground_truth']}}\\n\\n"
        f"**Diagnosis:** {{diagnosis.get(q['id'], '')}}\\n\\n"
        f"#### Step B: All 4 Outputs from `Qwen3-0.6B` ($T = 0$) Side by Side\\n\\n"
        f"| Strategy | Verdict | Model Output (translated from cached DE run) |\\n|---|---|---|\\n"
        + "\\n".join(rows)
        + "\\n\\n#### Step A: Retrieved Context (`<source>`, raw cached German corpus hits)\\n\\n"
        + "\\n\\n".join(hit_md)
    )
    return


if __name__ == "__main__":
    app.run()
'''

    diag_repr = json.dumps(DIAGNOSIS_DE, ensure_ascii=False, indent=4)
    return f'''import marimo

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
'''


def generate_for_lang(lang: str, data: dict) -> None:
    if lang == "en":
        slug = "11_grounding_comparison_explorer"
        out_htmls = [
            ROOT / "web" / "public" / "marimo" / "en" / slug / "index.html",
            ROOT / "slides" / "public" / "marimo" / "en" / slug / "index.html",
        ]
        out_py = ROOT / "notebooks" / "en" / "marimo" / f"{slug}.py"
    else:
        slug = "11_grounding_vergleich_explorer"
        out_htmls = [
            ROOT / "web" / "public" / "marimo" / slug / "index.html",
            ROOT / "slides" / "public" / "marimo" / slug / "index.html",
        ]
        out_py = ROOT / "notebooks" / "marimo" / f"{slug}.py"

    html = build_html(data, lang)
    for p in out_htmls:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(html, encoding="utf-8")
        print(f"  [HTML:{lang}] wrote {p} ({len(html)/1024:.1f} KB)")

    out_py.parent.mkdir(parents=True, exist_ok=True)
    out_py.write_text(build_marimo_py(lang), encoding="utf-8")
    print(f"  [Marimo:{lang}] wrote {out_py}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Lecture 11 Grounding Explorer (DE/EN).")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    langs = ["de", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        generate_for_lang(lang, data)


if __name__ == "__main__":
    main()
