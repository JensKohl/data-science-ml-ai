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
        # Vorlesung 11: 4-Wege-Grounding-Explorer (Qwen3-0.6B auf VL 01–10)
        Wählen Sie eine der sechs Kursfragen (**Q1–Q6**) sowie eine Grounding-Strategie, um die real gemessenen
        Antworten von `Qwen3-0.6B` ($T = 0$) und die zugehörige Retrieval-Diagnose zu inspizieren.
        """
    )
    return


@app.cell
def _(Path, json):
    fallback = {
        "questions": [
            {
                "id": "Q1",
                "label": "EU AI Act 2026 (Art. 4a)",
                "question": "Welcher neue Artikel ersetzt laut VO (EU) 2026/1744 den gestrichenen Art. 10 Abs. 5?",
                "ground_truth": "Art. 4a der VO (EU) 2026/1744 (VL 09).",
                "answers": {
                    "blank": {"status": "halluziniert", "text": "Art. 10 (erfunden bei T=0)."},
                    "boundaries": {"status": "verweigert", "text": "Nicht im Kontext enthalten."},
                    "markdown_no_chunk": {"status": "verweigert", "text": "Nicht im Kontext enthalten."},
                    "hybrid_rag": {"status": "verweigert", "text": "Nicht im Kontext enthalten."},
                },
            },
            {
                "id": "Q4",
                "label": "Qwen3-0.6B Architekturdaten",
                "question": "Wie viele Parameter, Blöcke, Query- und KV-Köpfe hat Qwen3-0.6B exakt?",
                "ground_truth": "596.049.920 Parameter, 28 Blöcke, 16 Query- und 8 KV-Köpfe (VL 10).",
                "answers": {
                    "blank": {"status": "halluziniert", "text": "Qwen3-0.6B hat exakt 12 Transformer-Blöcke (halluziniert!)."},
                    "boundaries": {"status": "verweigert", "text": "Nicht im Kontext enthalten."},
                    "markdown_no_chunk": {"status": "korrekt", "text": "596.049.920 Parameter, 28 Blöcke, 16 Query- und 8 KV-Köpfe."},
                    "hybrid_rag": {"status": "unvollstaendig", "text": "28 Blöcke, 16 Query- und 8 KV-Köpfe (Parameterzahl im 450-Z.-Chunk abgeschnitten!)."},
                },
            },
        ]
    }
    data = fallback
    for cand in [
        Path("assets/figures/src/vl11_grounding_data.json"),
        Path("../../assets/figures/src/vl11_grounding_data.json"),
    ]:
        if cand.exists():
            data = json.loads(cand.read_text(encoding="utf-8"))
            for q in data["questions"]:
                if q["id"] == "Q4" and "hybrid_rag" in q.get("answers", {}):
                    q["answers"]["hybrid_rag"]["status"] = "unvollstaendig"
            break
    return (data,)


@app.cell
def _(data, mo):
    q_opts = {f"{q['id']} · {q['label']}": q["id"] for q in data["questions"]}
    s_opts = {
        "1 · Blankes LLM (T = 0)": "blank",
        "2 · Boundaries-Prompt": "boundaries",
        "3 · Markdown ohne Chunking": "markdown_no_chunk",
        "4 · Hybrid-RAG (450 Z. Chunks)": "hybrid_rag",
    }
    q_sel = mo.ui.dropdown(options=q_opts, value=list(q_opts.keys())[0], label="Kursfrage")
    s_sel = mo.ui.dropdown(options=s_opts, value="3 · Markdown ohne Chunking", label="Strategie")
    mo.hstack([q_sel, s_sel])
    return q_sel, s_sel


@app.cell
def _(data, mo, q_sel, s_sel):
    q = next(item for item in data["questions"] if item["id"] == q_sel.value)
    ans = q["answers"][s_sel.value]
    status_lbl = {
        "korrekt": "Korrekt (belegt)",
        "korrekt_verweigert": "Korrekt verweigert",
        "verweigert": "Vorsichtig verweigert",
        "unvollstaendig": "Unvollständig (Chunk abgeschnitten)",
        "halluziniert": "Halluziniert / falsch",
    }.get(ans["status"], ans["status"])
    mo.md(
        f"### Sichtbarer Output · {q['id']} ({status_lbl})\n\n"
        f"**Frage:** {q['question']}\n\n"
        f"**Soll-Antwort:** {q['ground_truth'].replace('t*', 'τ*')}\n\n"
        f"**Antwort von `Qwen3-0.6B` ($T = 0$):**\n> {ans['text']}"
    )
    return


if __name__ == "__main__":
    app.run()
