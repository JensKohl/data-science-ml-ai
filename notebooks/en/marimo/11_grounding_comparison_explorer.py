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
        # Lecture 11: 4-Stage Grounding Explorer (Qwen3-0.6B on Lectures 01–10)
        Pick one of the six course questions (**Q1–Q6**) and a retrieval mode to inspect all four
        measured outputs from `Qwen3-0.6B` ($T = 0$), the technical diagnosis, and the retrieved
        context passages side by side.
        """
    )
    return


@app.cell
def _(Path, json):
    diagnosis = {
    "Q1": "Reality check despite a hit: Markdown places Art. 4a at rank 2 (VL09-S13) and abstains cautiously at rank 1 (0 harm). Hybrid RAG retrieves Art. 4a at rank 1, yet the tiny 0.6B model echoes the question without naming the specific article number (evidence of reading-capacity limits / intrinsic omission in a small SLM).",
    "Q2": "Chunking break live: the full Markdown section (VL08-S16) preserves the entire malaria results table → Qwen3-0.6B reads 96.5% and 0.992 flawlessly! Every chunked variant (BM25, Dense, Hybrid) slices the table after row 2 → retrieval miss and abstention.",
    "Q3": "Retrieval hit vs. reader strength: Markdown (rank 1: VL06-S15) and Dense Embeddings (Top-3) locate the profit curve (+€54,384 at τ* = 0.125), yet in the dense numerical passage the small 0.6B model abstains cautiously (0 hallucinations). Under Hybrid RAG, weak BM25 even pushes the right Dense chunk out of the Top-3.",
    "Q4": "Overlong section vs. surgical chunk: without a source, Qwen3-0.6B invents '12 blocks' about itself. The full Markdown section VL10-S09 (15,212 chars) is truncated at 5,500 chars → abstention. Hybrid RAG isolates the exact 450-char chunk VL10-S09-C20 → all four specs (596,049,920 / 28 / 16 / 8) 100% accurate!",
    "Q5": "Synonym victory for embeddings: the query deliberately avoids 'prevalence', 'base rate', and 'Bayes'. Markdown (rank 1) and all pure BM25 variants miss it; Dense Embeddings (multilingual-e5-small) and Hybrid RAG hit Lecture 06 right at rank 1 (though the 0.6B model still abstains cautiously when explaining).",
    "Q6": "Essential control test: without a source, the bare model fabricates 'Lecture Hall X at 2:00 PM' even at T = 0; all three strategies with Boundaries properly abstain on the unanswerable query."
}
    en_overlay = {
    "Q1": {
        "label": "EU AI Act 2026 (Art. 4a)",
        "category": "Recent 2026 Legal Fact",
        "question": "Under the Digital Omnibus 2026 (Regulation (EU) 2026/1744), which new article replaces the repealed Art. 10(5) in the EU AI Act for bias detection?",
        "ground_truth": "Art. 4a of Regulation (EU) 2026/1744 (Digital Omnibus on AI) replaces the repealed Art. 10(5) for bias detection (Lecture 09).",
        "answers": {
            "blank": "The new article replaces the repealed Art. 10(5) in the EU AI Act for bias detection.",
            "boundaries": "Not contained in the context.",
            "markdown_no_chunk": "Not contained in the context.",
            "hybrid_rag": "Under the Digital Omnibus 2026, the new article replaces the repealed Art. 10(5) in the EU AI Act."
        }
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
            "hybrid_rag": "Not contained in the context."
        }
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
            "hybrid_rag": "Not contained in the context."
        }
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
            "hybrid_rag": "Qwen3-0.6B has **596,049,920 parameters**, **28 identical decoder blocks**, and **16 query heads** with **8 KV heads** (16 × 128 = 2,048 head dimensions)."
        }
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
            "hybrid_rag": "Not contained in the context."
        }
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
            "hybrid_rag": "Not contained in the context."
        }
    }
}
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
    q_opts = {f"{q['id']} · {en_overlay[q['id']]['label']}": q["id"] for q in data["questions"]}
    m_opts = {
        "Chunk-free Markdown (index+grep)": "markdown_no_chunk",
        "Hybrid RAG (450 chars)": "hybrid_450",
        "Dense Embeddings Only (450 chars)": "dense_450",
        "BM25 Only (450 chars)": "bm25_450",
        "BM25 Small Chunks (200 chars)": "bm25_200",
        "BM25 Large Chunks (800 chars)": "bm25_800",
    }
    q_sel = mo.ui.dropdown(options=q_opts, value=list(q_opts.keys())[0], label="Course Question (Q1–Q6)")
    m_sel = mo.ui.dropdown(options=m_opts, value="Chunk-free Markdown (index+grep)", label="Step A · Retrieval Inspector")
    mo.hstack([q_sel, m_sel])
    return m_sel, q_sel


@app.cell
def _(data, diagnosis, en_overlay, m_sel, mo, q_sel):
    q = next(item for item in data["questions"] if item["id"] == q_sel.value)
    tr = en_overlay[q["id"]]
    status_lbl = {
        "korrekt": "Correct (grounded)",
        "korrekt_verweigert": "Correctly abstained",
        "verweigert": "Cautious abstention",
        "unvollstaendig": "Incomplete (partial figure missing)",
        "halluziniert": "Hallucinated / faulty",
    }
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
        rows.append(f"| **{title}** | **{st}** | {ans_txt} |")

    hits = q["retrieval"].get(m_sel.value, [])
    hit_md = []
    for i, h in enumerate(hits, 1):
        body = (h.get("text") or h.get("excerpt") or "")[:450].replace("\n", " ")
        hit_md.append(f"**#{i} · `{h['file']}` · {h['heading']}** ({h['chars']} chars · Score {h['score']})\n> {body}")

    mo.md(
        f"### {q['id']} · {tr['category']}\n\n"
        f"**Question:** {tr['question']}\n\n"
        f"**Target Answer:** {tr['ground_truth']}\n\n"
        f"**Diagnosis:** {diagnosis.get(q['id'], '')}\n\n"
        f"#### Step B: All 4 Outputs from `Qwen3-0.6B` ($T = 0$) Side by Side\n\n"
        f"| Strategy | Verdict | Model Output (translated from cached DE run) |\n|---|---|---|\n"
        + "\n".join(rows)
        + "\n\n#### Step A: Retrieved Context (`<source>`, raw cached German corpus hits)\n\n"
        + "\n\n".join(hit_md)
    )
    return


if __name__ == "__main__":
    app.run()
