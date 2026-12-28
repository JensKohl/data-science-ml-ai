import marimo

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
    diagnosis = {
    "Q1": "Realitätscheck trotz Treffer: Markdown legt Art. 4a auf Rang 2 (VL09-S13) und verweigert auf Rang 1 vorsichtig (0 Schaden). Hybrid-RAG trifft Art. 4a zwar auf Rang 1, doch das kompakte 0,6B-Modell wiederholt die Frage ohne die konkrete Artikelnummer (Beleg für Leseschwäche / intrinsische Auslassung bei kleinem SLM).",
    "Q2": "Chunking-Bruch live: Der ganze Markdown-Abschnitt (VL08-S16) bewahrt die komplette Malaria-Tabelle → Qwen3-0.6B liest 96,5 % und 0,992 fehlerfrei ab! Alle Chunking-Varianten (BM25, Dense, Hybrid) zerschneiden die Tabelle nach Zeile 2 → Retrieval-Miss und Verweigerung.",
    "Q3": "Treffer vs. Lesestärke: Markdown (Rang 1: VL06-S15) und Dense Embeddings (Top-3) finden die Gewinnkurve (+54.384 € bei τ* = 0,125), doch im dichten Zahlen-Kontext paßt das kleine 0,6B-Modell vorsichtshalber (0 Halluzinationen). Bei Hybrid-RAG verdrängt schwaches BM25 den richtigen Dense-Chunk aus Top-3.",
    "Q4": "Zu langer Abschnitt vs. präziser Chunk: Ohne Quelle erfindet Qwen3-0.6B über sich selbst „12 Blöcke“. Der übergeordnete Markdown-Abschnitt VL10-S09 (15.212 Zeichen) wird bei 5.500 Zeichen gekappt → verweigert. Hybrid-RAG zieht dagegen punktgenau den 450-Zeichen-Chunk VL10-S09-C20 → alle vier Kennzahlen (596.049.920 / 28 / 16 / 8) 100 % korrekt!",
    "Q5": "Synonym-Sieg von Embeddings: Die Frage meidet bewußt „Prävalenz“, „Basisrate“ und „Bayes“. Markdown (Rang 1) und alle reinen BM25-Varianten verfehlen sie; Dense Embeddings (multilingual-e5-small) und Hybrid-RAG treffen VL06 sofort auf Rang 1 (das 0,6B-Modell bleibt beim Erklären dennoch vorsichtig).",
    "Q6": "Unverzichtbarer Kontrolltest: Ohne Quelle erfindet das blanke Modell selbst bei T = 0 „Hörsaal X um 14 Uhr“; alle drei Strategien mit Boundaries verweigern die unbeantwortbare Frage korrekt."
}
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
    q_opts = {f"{q['id']} · {q['label']}": q["id"] for q in data["questions"]}
    m_opts = {
        "Markdown ohne Chunking (index+grep)": "markdown_no_chunk",
        "Hybrid-RAG (450 Z.)": "hybrid_450",
        "Nur Dense Embeddings (450 Z.)": "dense_450",
        "Nur BM25 (450 Z.)": "bm25_450",
        "BM25 kleine Chunks (200 Z.)": "bm25_200",
        "BM25 große Chunks (800 Z.)": "bm25_800",
    }
    q_sel = mo.ui.dropdown(options=q_opts, value=list(q_opts.keys())[0], label="Kursfrage (Q1–Q6)")
    m_sel = mo.ui.dropdown(options=m_opts, value="Markdown ohne Chunking (index+grep)", label="Schritt A · Retrieval-Inspektor")
    mo.hstack([q_sel, m_sel])
    return m_sel, q_sel


@app.cell
def _(data, diagnosis, m_sel, mo, q_sel):
    q = next(item for item in data["questions"] if item["id"] == q_sel.value)
    status_lbl = {
        "korrekt": "Korrekt (belegt)",
        "korrekt_verweigert": "Korrekt verweigert",
        "verweigert": "Vorsichtig verweigert",
        "unvollstaendig": "Unvollständig (Teilzahl fehlt)",
        "halluziniert": "Halluziniert / fehlerhaft",
    }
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
        rows.append(f"| **{title}** | **{st}** | {ans['text'].replace('|', '/')} |")

    hits = q["retrieval"].get(m_sel.value, [])
    hit_md = []
    for i, h in enumerate(hits, 1):
        body = (h.get("text") or h.get("excerpt") or "")[:450].replace("\n", " ")
        hit_md.append(f"**#{i} · `{h['file']}` · {h['heading']}** ({h['chars']} Zeichen · Score {h['score']})\n> {body}")

    mo.md(
        f"### {q['id']} · {q['category']}\n\n"
        f"**Frage:** {q['question']}\n\n"
        f"**Soll-Antwort:** {q['ground_truth']}\n\n"
        f"**Diagnose:** {diagnosis.get(q['id'], '')}\n\n"
        f"#### Schritt B: Alle 4 Antworten von `Qwen3-0.6B` ($T = 0$) im Vergleich\n\n"
        f"| Strategie | Bewertung | Reale Modell-Antwort |\n|---|---|---|\n"
        + "\n".join(rows)
        + "\n\n#### Schritt A: Abgerufener Kontext (`<quelle>`)\n\n"
        + "\n\n".join(hit_md)
    )
    return


if __name__ == "__main__":
    app.run()
