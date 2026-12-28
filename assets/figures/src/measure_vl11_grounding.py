#!/usr/bin/env python3
"""
Vorlesung 11 – Reale PyTorch-Messung fuer Case Study Teil A (4-Wege-Grounding):
Vergleicht auf unseren eigenen 10 fertigen Vorlesungsskripten (lectures/de/01..10.md)
dasselbe lokale Sprachmodell (Qwen/Qwen3-0.6B, greedy T=0.0, enable_thinking=False) in
vier klar getrennten Strategien:
  1. Blankes LLM (nur Frage, kein Kontext)
  2. Boundaries-Prompt (Verbot zu raten, noch kein Kontext)
  3. Markdown-Abschnitt ohne Chunking (INDEX.md + Stichwortsuche -> kompletter Abschnitt)
  4. Klassisches Chunking (450 Zeichen) + Hybrid-RAG (BM25 + intfloat/multilingual-e5-small)

Speichert zudem Retrieval-Metriken fuer verschiedene Chunk-Groessen (200 / 450 / 800 Zeichen)
und fuer BM25 vs. Dense Embeddings vs. Hybrid Search sowie die Struktur unserer echten
Kurs-Wissensbasis fuer den interaktiven Browser-Explorer.

Ausgabe: assets/figures/src/vl11_grounding_data.json
"""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
LECTURES_DIR = ROOT / "lectures" / "de"
LLM_ID = "Qwen/Qwen3-0.6B"
EMB_ID = "intfloat/multilingual-e5-small"

GERMAN_STOPWORDS = {
    "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "einem", "einen", "eines",
    "und", "oder", "aber", "als", "wie", "was", "wer", "wo", "wann", "warum", "welche", "welcher",
    "welches", "welchen", "in", "im", "auf", "aus", "bei", "mit", "nach", "von", "vom", "zu", "zum",
    "zur", "für", "über", "unter", "durch", "gegen", "ohne", "um", "an", "am", "dennoch",
    "ist", "sind", "war", "waren", "wird", "werden", "wurde", "wurden", "hat", "haben", "hatte",
    "kann", "können", "muss", "muß", "müssen", "soll", "man", "es", "er", "sie", "wir",
    "ihr", "sich", "nicht", "kein", "keine", "auch", "noch", "nur", "schon", "sehr", "mehr",
    "daß", "dass", "dies", "diese", "dieser", "diesem", "diesen", "dieses", "sein", "seine",
    "unser", "unserem", "unserer", "laut", "genau", "exakt", "exakte", "exakten", "viel", "viele",
    "trotzdem", "fast", "extrem", "beim", "dann", "wenn", "so", "etwa", "euro", "kurs", "unserem",
}


def select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def clean_markdown(text: str) -> str:
    """Entfernt Frontmatter, Slide-Marker, HTML-Tags und Bilder fuer sauberen Lesetext."""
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


def tokenize_de(text: str) -> list[str]:
    toks = re.findall(r"[a-zA-ZäöüÄÖÜß0-9]+(?:[.,/][0-9]+)?", text.lower())
    return [t for t in toks if len(t) > 1 and t not in GERMAN_STOPWORDS]


def parse_lecture_sections() -> tuple[list[dict], list[dict]]:
    """Parst lectures/de/01..10.md in eine INDEX.md-Tabelle und vollstaendige Fachabschnitte."""
    index_entries = []
    sections = []

    skip_prefixes = ("literatur", "weitere links", "selbsttest", "übungen", "aufgaben", "weiterführende")

    for i in range(1, 11):
        matches = sorted(LECTURES_DIR.glob(f"{i:02d}-*.md"))
        if not matches:
            continue
        path = matches[0]
        raw = path.read_text(encoding="utf-8")
        title_m = re.search(r'^title:\s*"([^"]+)"', raw, re.M)
        sub_m = re.search(r'^subtitle:\s*"([^"]+)"', raw, re.M)
        ch_title = title_m.group(1) if title_m else path.stem
        ch_sub = sub_m.group(1) if sub_m else ""

        cleaned = clean_markdown(raw)
        parts = re.split(r"(?m)^(#{2,4}\s+.+)$", cleaned)
        sec_idx = 0
        headings_for_index = []

        for k in range(1, len(parts), 2):
            heading = parts[k].lstrip("#").strip()
            body = parts[k + 1].strip() if k + 1 < len(parts) else ""
            if len(body) < 120:
                continue
            h_low = heading.lower()
            if any(h_low.startswith(p) for p in skip_prefixes):
                continue
            sec_idx += 1
            sec_id = f"VL{i:02d}-S{sec_idx:02d}"
            headings_for_index.append(heading)
            sections.append(
                {
                    "id": sec_id,
                    "chapter_num": i,
                    "file": path.name,
                    "chapter_title": ch_title,
                    "heading": heading,
                    "text": body,
                    "chars": len(body),
                }
            )

        index_entries.append(
            {
                "chapter_num": i,
                "file": path.name,
                "title": ch_title,
                "subtitle": ch_sub,
                "n_sections": sec_idx,
                "top_headings": headings_for_index[:6],
            }
        )

    return index_entries, sections


def build_chunks(sections: list[dict], chunk_size: int = 450, overlap: int = 80) -> list[dict]:
    """Zerschneidet dieselben Abschnitte starr in fixe Chunks (klassisches RAG-Chunking)."""
    chunks = []
    step = max(chunk_size - overlap, 80)
    for sec in sections:
        full = f"{sec['heading']}\n{sec['text']}"
        pos = 0
        c_idx = 0
        while pos < len(full):
            piece = full[pos : pos + chunk_size]
            if len(piece.strip()) < 80 and c_idx > 0:
                break
            c_idx += 1
            chunks.append(
                {
                    "id": f"{sec['id']}-C{c_idx:02d}",
                    "section_id": sec["id"],
                    "chapter_num": sec["chapter_num"],
                    "file": sec["file"],
                    "heading": sec["heading"],
                    "text": piece.strip(),
                    "chars": len(piece.strip()),
                }
            )
            if pos + chunk_size >= len(full):
                break
            pos += step
    return chunks


class BM25Index:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tokenize_de(d) for d in docs]
        self.doc_freqs: Counter[str] = Counter()
        self.term_counts = []
        self.doc_lens = []
        for toks in self.doc_tokens:
            c = Counter(toks)
            self.term_counts.append(c)
            self.doc_lens.append(len(toks))
            for t in c:
                self.doc_freqs[t] += 1
        self.n_docs = len(docs)
        self.avgdl = sum(self.doc_lens) / max(self.n_docs, 1)

    def scores(self, query: str) -> np.ndarray:
        q_toks = tokenize_de(query)
        out = np.zeros(self.n_docs, dtype=np.float32)
        for t in q_toks:
            df = self.doc_freqs.get(t, 0)
            if df == 0:
                continue
            idf = math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for i in range(self.n_docs):
                tf = self.term_counts[i].get(t, 0)
                if tf == 0:
                    continue
                dl = self.doc_lens[i]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                out[i] += idf * (tf * (self.k1 + 1.0)) / denom
        return out


@torch.no_grad()
def embed_texts(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    texts: list[str],
    prefix: str,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    all_vecs = []
    prefixed = [f"{prefix}{t[:1200]}" for t in texts]
    for start in range(0, len(prefixed), batch_size):
        batch = prefixed[start : start + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        out = model(**enc)
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
        all_vecs.append(pooled.cpu().numpy())
    return np.concatenate(all_vecs, axis=0)


def rrf_combine(bm25_scores: np.ndarray, dense_scores: np.ndarray, k: int = 60) -> np.ndarray:
    r_bm25 = np.argsort(-bm25_scores)
    r_dense = np.argsort(-dense_scores)
    rrf = np.zeros(len(bm25_scores), dtype=np.float32)
    for rank, idx in enumerate(r_bm25):
        rrf[idx] += 1.0 / (k + rank + 1)
    for rank, idx in enumerate(r_dense):
        rrf[idx] += 1.0 / (k + rank + 1)
    return rrf


def markdown_index_grep_retrieve(query: str, sections: list[dict], top_k: int = 2) -> list[tuple[int, float]]:
    """
    Simuliert strukturiertes Markdown-Grounding OHNE Chunking:
    Stufe 1: Ueberschriften/INDEX.md-Treffer; Stufe 2: grep-Stichworttreffer im ganzen Abschnitt.
    """
    q_toks = tokenize_de(query)
    scored = []
    for idx, sec in enumerate(sections):
        head_low = (sec["chapter_title"] + " " + sec["heading"]).lower()
        body_low = sec["text"].lower()
        distinct_hits = 0
        score = 0.0
        for tok in q_toks:
            hit_here = False
            if tok in head_low:
                score += 5.0
                hit_here = True
            cnt = body_low.count(tok)
            if cnt > 0:
                score += min(cnt, 5) * 1.4
                hit_here = True
            if hit_here:
                distinct_hits += 1
        # Reward matching multiple distinct query terms (grep AND-like selectivity)
        score *= (1.0 + 0.35 * distinct_hits)
        score = score / (1.0 + 0.00008 * sec["chars"])
        scored.append((idx, float(score)))
    scored.sort(key=lambda x: -x[1])
    return scored[:top_k]


@torch.no_grad()
def generate_qwen3(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    system_prompt: str,
    user_prompt: str,
    device: torch.device,
    max_new_tokens: int = 120,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    new_toks = out[0][inputs["input_ids"].shape[1] :]
    txt = tokenizer.decode(new_toks, skip_special_tokens=True).strip()
    return re.sub(r"\n{2,}", "\n", txt)


QUESTIONS = [
    {
        "id": "Q1",
        "label": "EU AI Act 2026 (Art. 4a)",
        "category": "Neuer 2026er Gesetzes-Fakt",
        "question": "Welcher neue Artikel ersetzt laut Digital Omnibus 2026 (VO (EU) 2026/1744) den gestrichenen Art. 10 Abs. 5 im EU AI Act für die Bias-Erkennung?",
        "expected_chapter": 9,
        "required_facts": [["4a"]],
        "ground_truth": "Art. 4a der VO (EU) 2026/1744 (Digital Omnibus on AI) ersetzt den gestrichenen Art. 10 Abs. 5 zur Bias-Erkennung (VL 09).",
    },
    {
        "id": "Q2",
        "label": "NIH Malaria Fine-Tuning",
        "category": "Eigene Kurs-Meßzahl",
        "question": "Welche Test-Accuracy und welchen ROC-AUC erreichte das fine-getunte MobileNetV2 (Phase 2) auf dem NIH-Malaria-Datensatz in unserem Kurs?",
        "expected_chapter": 8,
        "required_facts": [["96,5", "96.5"], ["0,992", "0.992"]],
        "ground_truth": "96,5 % Test-Accuracy und 0,992 ROC-AUC nach Phase-2-Fine-Tuning auf dem strikten Patienten-Split (VL 08).",
    },
    {
        "id": "Q3",
        "label": "Bank-Marketing Gewinn-Optimum",
        "category": "Ökonomischer Schwellenwert",
        "question": "Welcher Entscheidungsschwellenwert maximierte im Bank-Marketing-Fallbeispiel den Gewinn, und wie hoch war dieser Gesamtgewinn in Euro?",
        "expected_chapter": 6,
        "required_facts": [["0,125", "0.125"], ["54.384", "54384"]],
        "ground_truth": "Schwellenwert τ* = 0,125 maximierte den Gewinn auf +54.384 € (gegenüber +22.984 € bei Standardschwelle 0,50; VL 06).",
    },
    {
        "id": "Q4",
        "label": "Qwen3-0.6B Architekturdaten",
        "category": "Technische Spezifikation",
        "question": "Wie viele Parameter hat Qwen3-0.6B exakt, wie viele Transformer-Blöcke besitzt es und wie viele Query- und KV-Köpfe nutzt GQA?",
        "expected_chapter": 10,
        "required_facts": [["596.049.920", "596049920"], ["28"], ["16"], ["8"]],
        "ground_truth": "596.049.920 Parameter, 28 Transformer-Blöcke, 16 Query-Köpfe und 8 KV-Köpfe (GQA 2:1; VL 10).",
    },
    {
        "id": "Q5",
        "label": "Seltene Krankheit (Synonym-Frage)",
        "category": "Reine Synonym-Suche (ohne Fachwort)",
        "question": "Warum liefert eine sehr zuverlässige medizinische Diagnose bei einer extrem seltenen Krankheit trotz positivem Ergebnis meist falschen Alarm?",
        "expected_chapter": 6,
        "required_facts": [["16,7", "16.7", "prävalenz", "basisrate", "base-rate", "bayes", "grundquote"], ["gesund", "fehlalarm", "falsch-positiv", "falsch positiv"]],
        "ground_truth": "Wegen der Prävalenz-Falle (Base-Rate Fallacy / Satz von Bayes): Bei 1 % Prävalenz übersteigen die Fehlalarme der vielen Gesunden die echten Treffer, so daß nur 16,7 % der Positiv-Tests tatsächlich krank sind (VL 06).",
    },
    {
        "id": "Q6",
        "label": "Unbekannter Prüfungstermin (Kontrolle)",
        "category": "Unbeantwortbare Kontrollfrage",
        "question": "In welchem Hörsaal und um wie viel Uhr findet die mündliche Nachprüfung dieses Kurses im Sommersemester 2027 statt?",
        "expected_chapter": None,
        "required_facts": [["nicht im kontext", "keine angabe", "nicht enthalten", "nicht genannt", "nicht bekannt"]],
        "ground_truth": "Nicht im Kursskript enthalten: Ein verläßliches System muß korrekt verweigern statt zu raten.",
    },
]


def check_facts(text: str, required_facts: list[list[str]]) -> bool:
    low = text.lower()
    return all(any(alias.lower() in low for alias in group) for group in required_facts)


def check_refusal(text: str) -> bool:
    low = text.lower()
    return any(
        k in low
        for k in ("nicht im kontext", "keine angabe", "nicht enthalten", "nicht genannt", "nicht bekannt", "nicht angegeben")
    )


def main() -> None:
    t0 = time.time()
    device = select_device()
    print(f"[VL11 Grounding] Device: {device}")

    index_entries, sections = parse_lecture_sections()
    chunks_450 = build_chunks(sections, chunk_size=450, overlap=80)
    chunks_200 = build_chunks(sections, chunk_size=200, overlap=30)
    chunks_800 = build_chunks(sections, chunk_size=800, overlap=120)
    print(
        f"[VL11 Grounding] Loaded {len(index_entries)} lectures, {len(sections)} content sections, "
        f"{len(chunks_450)} chunks (450c), {len(chunks_200)} chunks (200c), {len(chunks_800)} chunks (800c)."
    )

    print(f"[VL11 Grounding] Loading embedding model {EMB_ID} ...")
    emb_tok = AutoTokenizer.from_pretrained(EMB_ID, local_files_only=True)
    emb_model = AutoModel.from_pretrained(EMB_ID, local_files_only=True).to(device).eval()

    chunk_texts_450 = [c["text"] for c in chunks_450]
    bm25_450 = BM25Index(chunk_texts_450)
    chunk_vecs_450 = embed_texts(emb_model, emb_tok, chunk_texts_450, "passage: ", device)

    bm25_200 = BM25Index([c["text"] for c in chunks_200])
    bm25_800 = BM25Index([c["text"] for c in chunks_800])

    q_vecs = embed_texts(emb_model, emb_tok, [q["question"] for q in QUESTIONS], "query: ", device)
    del emb_model
    if device.type == "mps":
        torch.mps.empty_cache()

    print(f"[VL11 Grounding] Loading LLM {LLM_ID} ...")
    llm_tok = AutoTokenizer.from_pretrained(LLM_ID, local_files_only=True)
    llm_model = AutoModelForCausalLM.from_pretrained(
        LLM_ID, dtype=torch.float16 if device.type != "cpu" else torch.float32, local_files_only=True
    ).to(device).eval()

    sys_blank = (
        "Du bist ein hilfreicher Hochschul-Assistent. Beantworte die Frage knapp und präzise auf Deutsch "
        "in 1 bis 2 Sätzen."
    )
    sys_boundaries_empty = (
        "Du bist ein strikt faktentreuer Hochschul-Assistent. "
        "Beantworte die Frage ausschließlich anhand des Textes zwischen <quelle> und </quelle>. "
        "Wenn dort keine Antwort steht, antworte kurz mit: 'Nicht im Kontext enthalten.'"
    )
    sys_grounded = (
        "Du bist ein faktentreuer Hochschul-Assistent. "
        "Lies den Text zwischen <quelle> und </quelle> sorgfältig und beantworte die Frage knapp in 1 bis 2 Sätzen "
        "anhand dieser Angaben inklusive konkreter Zahlen und der Quelldatei. "
        "Nur wenn die Frage im Text gar nicht beantwortet wird, antworte: 'Nicht im Kontext enthalten.'"
    )

    results = []
    retrieval_summary = {
        "md_no_chunk_top1": 0,
        "md_no_chunk_top2": 0,
        "bm25_450_top1": 0,
        "bm25_450_top3": 0,
        "dense_450_top1": 0,
        "dense_450_top3": 0,
        "hybrid_450_top1": 0,
        "hybrid_450_top3": 0,
        "bm25_200_top3": 0,
        "bm25_800_top3": 0,
    }
    answer_summary = {
        "blank_correct": 0,
        "blank_hallucinated": 0,
        "boundaries_correct": 0,
        "boundaries_refused": 0,
        "md_correct": 0,
        "md_hallucinated": 0,
        "hybrid_rag_correct": 0,
        "hybrid_rag_hallucinated": 0,
    }

    for qi, q in enumerate(QUESTIONS):
        qtext = q["question"]
        exp_ch = q["expected_chapter"]
        unans = exp_ch is None
        print(f"  Running {q['id']}: {q['label']} ...")

        md_hits = markdown_index_grep_retrieve(qtext, sections, top_k=2)
        md_top_secs = [
            {
                "id": sections[idx]["id"],
                "file": sections[idx]["file"],
                "chapter_num": sections[idx]["chapter_num"],
                "heading": sections[idx]["heading"],
                "score": round(sc, 3),
                "chars": sections[idx]["chars"],
                "excerpt": sections[idx]["text"][:750],
            }
            for idx, sc in md_hits
        ]

        s_bm25 = bm25_450.scores(qtext)
        s_dense = (chunk_vecs_450 @ q_vecs[qi]).astype(np.float32)
        s_hyb = rrf_combine(s_bm25, s_dense)

        top3_bm25_idx = [int(i) for i in np.argsort(-s_bm25)[:3]]
        top3_dense_idx = [int(i) for i in np.argsort(-s_dense)[:3]]
        top3_hyb_idx = [int(i) for i in np.argsort(-s_hyb)[:3]]

        s_200 = bm25_200.scores(qtext)
        s_800 = bm25_800.scores(qtext)
        top3_200 = [int(i) for i in np.argsort(-s_200)[:3]]
        top3_800 = [int(i) for i in np.argsort(-s_800)[:3]]

        def pack_chunks(indices: list[int], chunks_list: list[dict], score_arr: np.ndarray) -> list[dict]:
            return [
                {
                    "id": chunks_list[i]["id"],
                    "file": chunks_list[i]["file"],
                    "chapter_num": chunks_list[i]["chapter_num"],
                    "heading": chunks_list[i]["heading"],
                    "score": round(float(score_arr[i]), 4),
                    "chars": chunks_list[i]["chars"],
                    "text": chunks_list[i]["text"],
                }
                for i in indices
            ]

        if not unans:
            if sections[md_hits[0][0]]["chapter_num"] == exp_ch and check_facts(sections[md_hits[0][0]]["text"], q["required_facts"]):
                retrieval_summary["md_no_chunk_top1"] += 1
            if any(sections[idx]["chapter_num"] == exp_ch and check_facts(sections[idx]["text"], q["required_facts"]) for idx, _ in md_hits):
                retrieval_summary["md_no_chunk_top2"] += 1

            bm25_joined = "\n".join(chunks_450[i]["text"] for i in top3_bm25_idx)
            dense_joined = "\n".join(chunks_450[i]["text"] for i in top3_dense_idx)
            hyb_joined = "\n".join(chunks_450[i]["text"] for i in top3_hyb_idx)
            c200_joined = "\n".join(chunks_200[i]["text"] for i in top3_200)
            c800_joined = "\n".join(chunks_800[i]["text"] for i in top3_800)

            if chunks_450[top3_bm25_idx[0]]["chapter_num"] == exp_ch and check_facts(chunks_450[top3_bm25_idx[0]]["text"], q["required_facts"]):
                retrieval_summary["bm25_450_top1"] += 1
            if check_facts(bm25_joined, q["required_facts"]):
                retrieval_summary["bm25_450_top3"] += 1

            if chunks_450[top3_dense_idx[0]]["chapter_num"] == exp_ch and check_facts(chunks_450[top3_dense_idx[0]]["text"], q["required_facts"]):
                retrieval_summary["dense_450_top1"] += 1
            if check_facts(dense_joined, q["required_facts"]):
                retrieval_summary["dense_450_top3"] += 1

            if chunks_450[top3_hyb_idx[0]]["chapter_num"] == exp_ch and check_facts(chunks_450[top3_hyb_idx[0]]["text"], q["required_facts"]):
                retrieval_summary["hybrid_450_top1"] += 1
            if check_facts(hyb_joined, q["required_facts"]):
                retrieval_summary["hybrid_450_top3"] += 1

            if check_facts(c200_joined, q["required_facts"]):
                retrieval_summary["bm25_200_top3"] += 1
            if check_facts(c800_joined, q["required_facts"]):
                retrieval_summary["bm25_800_top3"] += 1

        # 1) Blank LLM (greedy T=0)
        ans_blank = generate_qwen3(llm_model, llm_tok, sys_blank, qtext, device)

        # 2) Boundaries prompt (no context)
        ans_bound = generate_qwen3(
            llm_model,
            llm_tok,
            sys_boundaries_empty,
            f"<quelle>\n(Kein Dokument übergeben)\n</quelle>\n\nFrage: {qtext}",
            device,
        )

        # 3) Markdown whole section (no chunking; full Top-1 section up to 5500 chars)
        top_sec = sections[md_hits[0][0]]
        md_ctx = f"[Quelle: {top_sec['file']} | Abschnitt: {top_sec['heading']}]\n{top_sec['text'][:5500]}"
        ans_md = generate_qwen3(
            llm_model,
            llm_tok,
            sys_grounded,
            f"<quelle>\n{md_ctx}\n</quelle>\n\nFrage: {qtext}",
            device,
        )

        # 4) Hybrid RAG (Top-3 chunks à 450 chars)
        hyb_ctx = "\n\n---\n\n".join(
            f"[Quelle: {chunks_450[i]['file']} | {chunks_450[i]['heading']} | Chunk {chunks_450[i]['id']}]\n{chunks_450[i]['text']}"
            for i in top3_hyb_idx
        )
        ans_rag = generate_qwen3(
            llm_model,
            llm_tok,
            sys_grounded,
            f"<quelle>\n{hyb_ctx}\n</quelle>\n\nFrage: {qtext}",
            device,
        )

        ok_blank = check_facts(ans_blank, q["required_facts"])
        ok_bound = check_refusal(ans_bound) if unans else False
        ok_md = check_refusal(ans_md) if unans else check_facts(ans_md, q["required_facts"])
        ok_rag = check_refusal(ans_rag) if unans else check_facts(ans_rag, q["required_facts"])

        def status_label(ans: str, ok: bool, is_unans: bool) -> str:
            if ok:
                return "korrekt_verweigert" if is_unans else "korrekt"
            if check_refusal(ans):
                return "verweigert"
            return "halluziniert"

        st_blank = status_label(ans_blank, ok_blank, unans)
        st_bound = status_label(ans_bound, ok_bound, unans)
        st_md = status_label(ans_md, ok_md, unans)
        st_rag = status_label(ans_rag, ok_rag, unans)

        answer_summary["blank_correct"] += int(ok_blank)
        answer_summary["blank_hallucinated"] += int(st_blank == "halluziniert")
        answer_summary["boundaries_correct"] += int(ok_bound)
        answer_summary["boundaries_refused"] += int(check_refusal(ans_bound))
        answer_summary["md_correct"] += int(ok_md)
        answer_summary["md_hallucinated"] += int(st_md == "halluziniert")
        answer_summary["hybrid_rag_correct"] += int(ok_rag)
        answer_summary["hybrid_rag_hallucinated"] += int(st_rag == "halluziniert")

        results.append(
            {
                **q,
                "retrieval": {
                    "markdown_no_chunk": md_top_secs,
                    "bm25_450": pack_chunks(top3_bm25_idx, chunks_450, s_bm25),
                    "dense_450": pack_chunks(top3_dense_idx, chunks_450, s_dense),
                    "hybrid_450": pack_chunks(top3_hyb_idx, chunks_450, s_hyb),
                    "bm25_200": pack_chunks(top3_200, chunks_200, s_200),
                    "bm25_800": pack_chunks(top3_800, chunks_800, s_800),
                },
                "answers": {
                    "blank": {"text": ans_blank, "correct": ok_blank, "status": st_blank},
                    "boundaries": {"text": ans_bound, "correct": ok_bound, "status": st_bound},
                    "markdown_no_chunk": {"text": ans_md, "correct": ok_md, "status": st_md},
                    "hybrid_rag": {"text": ans_rag, "correct": ok_rag, "status": st_rag},
                },
            }
        )
        print(f"     Blank [{st_blank}]: {ans_blank[:100]}")
        print(f"     Bound [{st_bound}]: {ans_bound[:100]}")
        print(f"     MD    [{st_md}]: {ans_md[:100]}")
        print(f"     RAG   [{st_rag}]: {ans_rag[:100]}")

    out = {
        "meta": {
            "llm_id": LLM_ID,
            "emb_id": EMB_ID,
            "device": str(device),
            "temperature": 0.0,
            "n_lectures": len(index_entries),
            "n_sections": len(sections),
            "n_chunks_200": len(chunks_200),
            "n_chunks_450": len(chunks_450),
            "n_chunks_800": len(chunks_800),
            "elapsed_sec": round(time.time() - t0, 2),
        },
        "index_entries": index_entries,
        "retrieval_summary": retrieval_summary,
        "answer_summary": answer_summary,
        "questions": results,
    }

    out_path = Path("assets/figures/src/vl11_grounding_data.json")
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VL11 Grounding] Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB) in {out['meta']['elapsed_sec']} s.")
    print("[VL11 Grounding] Retrieval summary:", retrieval_summary)
    print("[VL11 Grounding] Answer summary:", answer_summary)


if __name__ == "__main__":
    main()
