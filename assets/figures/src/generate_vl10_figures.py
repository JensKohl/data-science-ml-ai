"""Generate reproducible publication-grade figures for Vorlesung 10 from real Qwen3-0.6B measurements.

Reads assets/figures/src/vl10_qwen3_data.json (created by measure_vl10_qwen3.py)
and writes 4 PNG figures to assets/figures/ (copied into web/public/figures/ by build scripts).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = Path(__file__).resolve().parent / "vl10_qwen3_data.json"
FIG_DIR = ROOT / "assets" / "figures"

# Course calm visual palette
PETROL = "#2c5f76"
PETROL_DARK = "#1f485b"
TEAL = "#2c7a6b"
AMBER = "#b8732a"
SLATE = "#64748b"
WARN = "#c0483a"
BG = "#ffffff"
GRID = "#e2e8f0"
TEXT = "#1e293b"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial Unicode MS", "Heiti SC", "Hiragino Sans GB"],
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.labelcolor": TEXT,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": TEXT,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.dpi": 220,
    "savefig.bbox": "tight",
})


def softmax_temp(logits: np.ndarray, temp: float) -> np.ndarray:
    scaled = logits / max(temp, 1e-4)
    scaled = scaled - np.max(scaled)
    e = np.exp(scaled)
    return e / np.sum(e)


def fig1_bpe_tokens(data: dict) -> None:
    par = data["parallel_texts"]
    labels = [p["label"] for p in par]
    gpt2 = [p["gpt2_n_tokens"] for p in par]
    gpt4 = [p["gpt4_cl100k_n_tokens"] for p in par]
    gpt4o = [p["gpt4o_n_tokens"] for p in par]
    qwen3 = [p["qwen3_n_tokens"] for p in par]

    # --- 1A. Standalone wide slide figure: 4 real BPE tokenizers across languages & special cases ---
    fig_s, ax = plt.subplots(figsize=(10.6, 4.35))
    y = np.arange(len(labels))
    h = 0.19
    b1 = ax.barh(y - 1.5 * h, gpt2, height=h, color=SLATE, alpha=0.82, label="GPT-2 (2019 · r50k, 50k Vok.)")
    b2 = ax.barh(y - 0.5 * h, gpt4, height=h, color="#4f839c", alpha=0.90, label="GPT-4 / Llama-Ära (cl100k, 100k Vok.)")
    b3 = ax.barh(y + 0.5 * h, gpt4o, height=h, color=AMBER, alpha=0.90, label="GPT-4o (o200k, 200k Vok.)")
    b4 = ax.barh(y + 1.5 * h, qwen3, height=h, color=TEAL, label="Qwen3 (2025 · BPE, 152k Vok.)")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.8, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel("Anzahl Tokens (weniger = niedrigere Kosten & mehr Kontext; Ausnahme: Einzelziffern)", fontsize=9.2)
    ax.set_title("Empirischer BPE-Vergleich über vier Tokenizer-Generationen (gleicher Satz in 4 Sprachen + Sonderfälle)",
                 fontsize=10.8, fontweight="bold", pad=10)
    ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    max_x = max(max(gpt2), max(gpt4), max(gpt4o), max(qwen3))
    ax.set_xlim(0, max_x * 1.24)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.45, bar.get_y() + bar.get_height() / 2, f"{int(w)}",
                    va="center", ha="left", fontsize=7.9, color="#334155")

    ax.annotate("6× kompakter\n(42 → 7 Tokens)",
                xy=(8.4, 3 + 1.5 * h), xytext=(26.5, 3.35),
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.4),
                fontsize=8.2, fontweight="bold", color=TEAL,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#f1f8f6", edgecolor=TEAL))
    ax.annotate("Bewußter Einzelziffern-Split\nfür stabilere Arithmetik",
                xy=(34.4, 5 + 1.5 * h), xytext=(35.5, 4.30),
                arrowprops=dict(arrowstyle="->", color=PETROL_DARK, lw=1.4),
                fontsize=8.0, fontweight="bold", color=PETROL_DARK,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#f1f7fa", edgecolor=PETROL))

    ax.legend(loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.3)
    fig_s.tight_layout()
    out_s = FIG_DIR / "10-bpe-token-vergleich-sprachen.png"
    fig_s.savefig(out_s)
    plt.close(fig_s)
    print(f"Wrote {out_s}")

    # --- 1B. Standalone wide figure for Webbook Section 4: 7 Klassiker + Kontrollsatz (GPT-2 vs. Qwen3) ---
    sents = data["sentences"]
    s_labels = [
        "DE: Kafka (Verwandlung)",
        "DE: Kafka (Proceß)",
        "DE: Goethe (Faust I)",
        "EN: Shakespeare (Hamlet)",
        "EN: Dickens (Two Cities)",
        "ES: Cervantes (Quijote)",
        "Chin.: Three Kingdoms",
        "DE: Kontrollsatz (Kaffee)",
    ]
    g2_s = [s["gpt2_n_tokens"] for s in sents]
    q3_s = [s["qwen3_n_tokens"] for s in sents]

    fig_k, axk = plt.subplots(figsize=(10.2, 4.35))
    y2 = np.arange(len(s_labels))
    h2 = 0.34
    axk.barh(y2 - h2 / 2, g2_s, height=h2, color=SLATE, alpha=0.82, label="GPT-2 Tokenizer (2019 · 50k Vok.)")
    axk.barh(y2 + h2 / 2, q3_s, height=h2, color=TEAL, label="Qwen3 Tokenizer (2025 · 152k Vok.)")

    axk.set_yticks(y2)
    axk.set_yticklabels(s_labels, fontsize=9.5, fontweight="bold")
    axk.invert_yaxis()
    axk.set_xlabel("Anzahl Tokens für den jeweiligen vollständigen Eingabesatz", fontsize=9.1)
    axk.set_title("Token-Vergleich unserer 7 Weltliteratur-Klassiker + Kontrollsatz (GPT-2 vs. Qwen3)",
                  fontsize=10.8, fontweight="bold", pad=10)
    axk.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
    axk.set_axisbelow(True)
    axk.spines["top"].set_visible(False)
    axk.spines["right"].set_visible(False)
    max_x2 = max(max(g2_s), max(q3_s))
    axk.set_xlim(0, max_x2 * 1.24)

    for i, (g2v, q3v) in enumerate(zip(g2_s, q3_s)):
        axk.text(g2v + 0.6, y2[i] - h2 / 2, f"{g2v}", va="center", ha="left", fontsize=8.4, color="#475569")
        ratio = g2v / max(q3v, 1)
        ratio_de = f"{ratio:.1f}".replace(".", ",")
        axk.text(q3v + 0.6, y2[i] + h2 / 2, f"{q3v} ({ratio_de}× kompakter)" if ratio >= 1.35 else f"{q3v}",
                 va="center", ha="left", fontsize=8.4, fontweight="bold" if ratio >= 1.35 else "normal",
                 color=TEAL if ratio >= 1.35 else "#334155")
    axk.legend(loc="lower right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.4)
    fig_k.tight_layout()
    out_k = FIG_DIR / "10-bpe-token-vergleich-klassiker.png"
    fig_k.savefig(out_k)
    plt.close(fig_k)
    print(f"Wrote {out_k}")

    # --- 1C. Keep combined figure updated as well for backwards compatibility ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.55), gridspec_kw={"width_ratios": [1.08, 1.12]})

    b1 = ax1.barh(y - 1.5 * h, gpt2, height=h, color=SLATE, alpha=0.82, label="GPT-2 (50k)")
    b2 = ax1.barh(y - 0.5 * h, gpt4, height=h, color="#4f839c", alpha=0.90, label="GPT-4 (100k)")
    b3 = ax1.barh(y + 0.5 * h, gpt4o, height=h, color=AMBER, alpha=0.90, label="GPT-4o (200k)")
    b4 = ax1.barh(y + 1.5 * h, qwen3, height=h, color=TEAL, label="Qwen3 (152k)")

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=9.1, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlabel("Anzahl Tokens (weniger = günstiger & mehr Kontext)", fontsize=8.9)
    ax1.set_title("A. Gleiche Bedeutung, 4 Sprachen + Sonderfälle", fontsize=10.3, fontweight="bold", pad=9)
    ax1.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.set_xlim(0, max_x * 1.18)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            w = bar.get_width()
            ax1.text(w + 0.45, bar.get_y() + bar.get_height() / 2, f"{int(w)}",
                     va="center", ha="left", fontsize=7.4, color="#334155")
    ax1.legend(loc="upper right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=7.8)

    ax2.barh(y2 - h2 / 2, g2_s, height=h2, color=SLATE, alpha=0.80, label="GPT-2 Tokenizer (2019)")
    ax2.barh(y2 + h2 / 2, q3_s, height=h2, color=TEAL, label="Qwen3 Tokenizer (2025)")

    ax2.set_yticks(y2)
    ax2.set_yticklabels(s_labels, fontsize=8.9, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlabel("Anzahl Tokens für den jeweiligen Testsatz", fontsize=8.9)
    ax2.set_title("B. Unsere 7 Klassiker + Kontrollsatz (GPT-2 vs. Qwen3)", fontsize=10.3, fontweight="bold", pad=9)
    ax2.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.set_xlim(0, max_x2 * 1.24)

    for i, (g2v, q3v) in enumerate(zip(g2_s, q3_s)):
        ax2.text(g2v + 0.6, y2[i] - h2 / 2, f"{g2v}", va="center", ha="left", fontsize=7.8, color="#475569")
        ratio = g2v / max(q3v, 1)
        ratio_de = f"{ratio:.1f}".replace(".", ",")
        ax2.text(q3v + 0.6, y2[i] + h2 / 2, f"{q3v} ({ratio_de}× kompakter)" if ratio >= 1.35 else f"{q3v}",
                 va="center", ha="left", fontsize=7.8, fontweight="bold" if ratio >= 1.35 else "normal",
                 color=TEAL if ratio >= 1.35 else "#334155")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True,
               facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.2)

    fig.suptitle("Subword-Tokenisierung (BPE) in der Praxis: Sprach-Effizienz und Tokenizer-Bias",
                 fontsize=12.0, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "10-bpe-token-vergleich.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def fig2_attention_heatmap(data: dict) -> None:
    probes = {p["id"]: p for p in data["attention_probes"]}
    p_left = probes["three_kingdoms_attn"]
    p_right = probes["dickens_parallel"]

    # Arial Unicode MS covers CJK, Latin, German umlauts, and math symbols in a single crisp font
    with plt.rc_context({"font.sans-serif": ["Arial Unicode MS", "DejaVu Sans"]}):
        fig, (ax0, ax1, cax) = plt.subplots(
            1, 3, figsize=(13.8, 7.2),
            gridspec_kw={"width_ratios": [1.0, 1.15, 0.042], "wspace": 0.14},
        )
        im_last = None
        for idx, (ax, probe, subtitle) in enumerate([
            (ax0, p_left, "A. Spiegelmuster: Three Kingdoms (分久必合，合久必 → 分)"),
            (ax1, p_right, "B. Parallelismus: Dickens (age of wisdom … age of → foolishness)"),
        ]):
            mat = np.array(probe["best_matrix"], dtype=float)
            n = mat.shape[0]
            masked = np.ma.masked_where(np.triu(np.ones((n, n), dtype=bool), k=1), mat)

            cmap = plt.get_cmap("Blues").copy()
            cmap.set_bad(color="#f1f5f9")

            im_last = ax.imshow(masked, cmap=cmap, vmin=0.0, vmax=0.85, aspect="equal")

            toks = [t.replace(" ", "·").replace("\n", "↵") for t in probe["tokens"]]
            ax.set_xticks(range(n))
            ax.set_yticks(range(n))
            fs = 12.2 if n <= 15 else 10.2
            ax.set_xticklabels(toks, rotation=50, ha="right", fontsize=fs)
            ax.set_yticklabels(toks, fontsize=fs)
            ax.set_xlabel("Schaut zurück auf Schlüssel-Token (Key)", fontsize=12.0, fontweight="bold")
            if idx == 0:
                ax.set_ylabel("Aktuelles Anfrage-Token (Query)", fontsize=12.0, fontweight="bold")
            ax.set_title(f"{subtitle}\nQwen3-0.6B-Base (Schicht {probe['best_layer']}, Kopf {probe['best_head']})",
                         fontsize=12.4, fontweight="bold", pad=12)

            thresh = 0.20 if n <= 15 else 0.45
            for i in range(n):
                for j in range(i + 1):
                    val = mat[i, j]
                    if val >= thresh and (n <= 15 or j > 0):
                        val_str = f"{val:.2f}".replace(".", ",")
                        ax.text(j, i, val_str, ha="center", va="center", fontsize=9.8 if n <= 15 else 6.8,
                                color="white" if val > 0.45 else TEXT, fontweight="bold" if n <= 15 else "semibold")

            ax.text(n * 0.72, n * 0.22, "Kausal maskiert\n(nachfolgende Tokens = −∞)",
                    ha="center", va="center", fontsize=10.8, color="#475569", style="italic",
                    bbox=dict(boxstyle="round,pad=0.40", facecolor="#ffffff", edgecolor="#cbd5e1", alpha=0.95))

        cb = fig.colorbar(im_last, cax=cax)
        cb.set_label("Attention-Gewicht", fontsize=11.6)
        cb.ax.tick_params(labelsize=10.4)
        cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.1f}".replace(".", ",")))

        fig.suptitle("Echte kausal maskierte Self-Attention aus Qwen3-0.6B-Base: Fernbezug & Spiegelmuster",
                     fontsize=15.0, fontweight="bold", y=0.98)
        fig.subplots_adjust(left=0.075, right=0.925, top=0.855, bottom=0.175, wspace=0.16)
        out = FIG_DIR / "10-attention-heatmap-qwen3.png"
        fig.savefig(out)
        plt.close(fig)
        print(f"Wrote {out}")


def clean_tok_label(s: str) -> str:
    s_disp = s.replace("\n", "↵").replace("\t", "⇥")
    if s_disp.startswith(" "):
        s_disp = "·" + s_disp[1:]
    return s_disp if s_disp else "<leer>"


def fig3_temperature_next_token(data: dict) -> None:
    sents = {s["id"]: s for s in data["sentences"]}
    s_mem = sents["shakespeare_hamlet"]
    s_open = sents["control_kaffee"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.45))

    for ax, s, title in [
        (ax1, s_mem, "A. Klassiker-Memorierung: Hamlet („… that is the …“)"),
        (ax2, s_open, "B. Offener Kontrollsatz („… Kaffee über den …“)"),
    ]:
        items = s["base_next"]["top_tokens"][:8]
        logits = np.array([it["logit"] for it in items], dtype=float)
        # Note: use exact prob_t1 from full 151k vocab for T=1.0, and rescale top-16 + tail proxy cleanly:
        all_items = s["base_next"]["top_tokens"]
        all_logits = np.array([it["logit"] for it in all_items], dtype=float)
        # Model remaining vocabulary tail cleanly as M_tail small tokens strictly below min(all_logits)
        top_sum_t1 = sum(it["prob_t1"] for it in all_items)
        tail_mass = max(1e-7, 1.0 - top_sum_t1)
        logZ_t1 = all_logits[0] - math.log(max(all_items[0]["prob_t1"], 1e-12))
        m_tail = 500
        each_tail_logit = min(float(all_logits[-1]) - 0.15, logZ_t1 + math.log(tail_mass / m_tail))
        # Exact temperature-scaled softmax with m_tail identical tail tokens
        def scaled_probs(temp: float) -> np.ndarray:
            sc_top = all_logits / temp
            sc_tail = each_tail_logit / temp
            mx = max(float(np.max(sc_top)), sc_tail)
            e_top = np.exp(sc_top - mx)
            e_tail = m_tail * math.exp(sc_tail - mx)
            return (e_top / (np.sum(e_top) + e_tail))[:8] * 100.0

        p_low = scaled_probs(0.25)
        p_mid = np.array([it["prob_t1"] * 100.0 for it in items])
        p_high = scaled_probs(1.60)

        tok_labels = [clean_tok_label(it["token"]) for it in items]
        y = np.arange(len(tok_labels))
        h = 0.25
        ax.barh(y - h, p_low, height=h, color=PETROL_DARK, label="T = 0,25 (fokussiert)")
        ax.barh(y, p_mid, height=h, color=TEAL, label="T = 1,00 (Standard)")
        ax.barh(y + h, p_high, height=h, color=AMBER, alpha=0.88, label="T = 1,60 (breiter / kreativer)")

        ax.set_yticks(y)
        ax.set_yticklabels(tok_labels, fontsize=9.1, fontweight="bold")
        ax.invert_yaxis()
        ax.set_xlabel("Wahrscheinlichkeit für nächstes Token (%)", fontsize=8.9)
        h_de = f"{s['base_next']['entropy_bits']:.2f}".replace(".", ",")
        ax.set_title(f"{title}\nEntropie H = {h_de} Bit",
                     fontsize=9.8, fontweight="bold", pad=8)
        ax.grid(axis="x", color=GRID, linestyle="--", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        max_p = max(float(p_low.max()), float(p_mid.max()), float(p_high.max()))
        ax.set_xlim(0, min(111, max_p * 1.22))

        for i in range(len(items)):
            p_de = f"{p_mid[i]:.1f}".replace(".", ",")
            ax.text(p_mid[i] + 0.8, y[i], f"{p_de} %", va="center", ha="left",
                    fontsize=8.2, fontweight="bold", color=TEAL)

        ax.legend(loc="lower right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.0)

    fig.suptitle("Echte Next-Token-Verteilung aus Qwen3-0.6B-Base: Memorierung vs. echte Offenheit unter Temperatur T",
                 fontsize=11.6, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "10-temperatur-next-token.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def fig4_complexity_kv_cache(data: dict) -> None:
    arch = data["architecture"]
    L = arch["num_hidden_layers"]
    n_q = arch["num_attention_heads"]
    n_kv = arch["num_key_value_heads"]
    d_head = arch["head_dim"]

    n_vals = np.array([512, 1024, 2048, 4096, 8192, 16384, 32768], dtype=float)

    # Left: Relative Attention pairs vs. linear recurrent steps (normalized to n=512 -> 1.0)
    lin_rel = n_vals / n_vals[0]
    quad_rel = (n_vals / n_vals[0]) ** 2

    # Right: Exact KV-Cache memory in MB (BF16 = 2 bytes per element, K and V = factor 2)
    # bytes = 2 (K+V) * L * n_kv_heads * d_head * n * 2 (BF16 bytes)
    kv_gqa_mb = (2 * L * n_kv * d_head * n_vals * 2) / (1024 ** 2)
    kv_mha_mb = (2 * L * n_q * d_head * n_vals * 2) / (1024 ** 2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.15))

    ax1.plot(n_vals / 1000, quad_rel, marker="o", linewidth=2.5, color=AMBER,
             label="Transformer-Attention: O(n²) Paare")
    ax1.plot(n_vals / 1000, lin_rel, marker="s", linewidth=2.5, color=TEAL,
             label="RNN / Mamba / xLSTM: O(n) linear")
    ax1.set_yscale("log")
    ax1.set_xlabel("Kontextlänge n (in Tausend Tokens)", fontsize=9.0)
    ax1.set_ylabel("Relativer Rechenaufwand (Log-Skala, n=512 → 1×)", fontsize=8.8)
    ax1.set_title("A. Inferenz-Aufwand: Warum lange Kontexte teuer sind", fontsize=10.2, fontweight="bold", pad=8)
    ax1.grid(True, which="both", color=GRID, linestyle="--", linewidth=0.65)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.3)
    ax1.annotate("64× längerer Kontext\n= 4.096× mehr Paare!",
                 xy=(32.768, 4096), xytext=(12.5, 195),
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.6),
                 fontsize=8.3, fontweight="bold", color="#9a5b13",
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffaf3", edgecolor=AMBER))

    ax2.plot(n_vals / 1000, kv_mha_mb, marker="o", linewidth=2.3, linestyle="--", color=SLATE,
             label=f"Klassische MHA ({n_q} KV-Köpfe, wie 2017)")
    ax2.plot(n_vals / 1000, kv_gqa_mb, marker="s", linewidth=2.5, color=PETROL,
             label=f"Qwen3 GQA ({n_kv} KV-Köpfe für {n_q} Q-Köpfe)")
    ax2.fill_between(n_vals / 1000, kv_gqa_mb, kv_mha_mb, color=PETROL, alpha=0.12, label="50 % Speicherersparnis durch GQA")
    ax2.set_xlabel("Kontextlänge n (in Tausend Tokens)", fontsize=9.0)
    ax2.set_ylabel("KV-Cache-Speicher pro Anfrage (MiB, BF16)", fontsize=8.8)
    ax2.set_title(f"B. KV-Cache in Qwen3-0.6B ({L} Schichten): Effekt von GQA", fontsize=10.2, fontweight="bold", pad=8)
    ax2.grid(True, color=GRID, linestyle="--", linewidth=0.7)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=8.1)

    gqa_str = f"{kv_gqa_mb[-1]:,.0f}".replace(",", ".")
    mha_str = f"{kv_mha_mb[-1]:,.0f}".replace(",", ".")
    ax2.annotate(f"{gqa_str} MiB statt {mha_str} MiB\nbei 32k Kontext",
                 xy=(32.768, kv_gqa_mb[-1]), xytext=(16.5, 950),
                 arrowprops=dict(arrowstyle="->", color=PETROL, lw=1.5),
                 fontsize=8.4, fontweight="bold", color=PETROL_DARK,
                 bbox=dict(boxstyle="round,pad=0.35", facecolor="#f1f7fa", edgecolor=PETROL))

    fig.suptitle("Der Preis der parallelen Aufmerksamkeit: Quadratische Inferenz O(n²) und KV-Cache-Optimierung",
                 fontsize=11.6, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = FIG_DIR / "10-komplexitaet-kontextfenster.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Wrote {out}")


def main() -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig1_bpe_tokens(data)
    fig2_attention_heatmap(data)
    fig3_temperature_next_token(data)
    fig4_complexity_kv_cache(data)


if __name__ == "__main__":
    main()
