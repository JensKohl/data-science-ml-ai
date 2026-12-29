#!/usr/bin/env python3
"""
Erzeugt reproduzierbare Konzept- und Datengrafiken für Anhang E1, E2 und Anhang F
(mit --lang de|en|all Unterstützung):
  1. anhang-e1-titanic-eda.png            (2-Panel-EDA auf titanic3.csv: sex × pclass & Altersverteilung)
  2. anhang-e2-kohl-test-pyramid.png      (Original-Fig. 2 aus Kohl et al. 2026; unveränderter EN-Sync)
  3. anhang-e2-otel-trace-waterfall.png   (OpenTelemetry-Trace-Waterfall eines Agenten-Laufs)
  4. anhang-f-01-recursive-depth.png      (Standard-Transformer vs. CoT vs. Recursive/Looped)
  5. anhang-f-02-causal-ml-dag.png        (DAG mit Confounder/Collider & Double/Debiased ML)
  6. anhang-f-03-world-models-jepa.png    (Pixel-Vorhersage vs. PMAX/JEPA + MPC-Planer & paralleler VLA-Pfad)
  7. anhang-f-04-mech-interp-oversight.png(Attribution Graphs / SAE & Weak-to-Strong-Lücke)
  8. anhang-f-05-efficiency-scaling.png   (O(n^2) vs. O(n) & 70B-Modell-Speicher bis BitNet b1.58)

Farb-Protokoll gemäß AUTHORING_GUIDE.md:
  - Petrol (#156082), Schieferblau (#3b7ea1), Cyan (#45B0E1), Violett (#6d4c9e), Grün (#2a7b4f)
  - Rot (#c0392b) AUSSCHLIESSLICH für Fehler, Engpässe, Risiken oder Alignment-/Skalierungslücken.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]


def dest_dirs(lang: str) -> list[Path]:
    if lang == "en":
        return [
            ROOT / "assets" / "figures" / "en",
            ROOT / "web" / "public" / "figures" / "en",
            ROOT / "slides" / "public" / "figures" / "en",
        ]
    return [
        ROOT / "assets" / "figures",
        ROOT / "web" / "public" / "figures",
        ROOT / "slides" / "public" / "figures",
    ]


PETROL = "#156082"
SLATE = "#3b7ea1"
CYAN = "#45B0E1"
VIOLET = "#6d4c9e"
GREEN = "#2a7b4f"
RED = "#c0392b"
DARK = "#1e293b"
MUTED = "#475569"
LIGHT_BG = "#f8fafc"
BORDER = "#cbd5e1"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "axes.edgecolor": BORDER,
        "axes.linewidth": 1.0,
    }
)


def fmt_dec(val: float, digits: int, lang: str) -> str:
    s = f"{val:.{digits}f}"
    return s.replace(".", ",") if lang == "de" else s


def fmt_pct(val: float, digits: int, lang: str) -> str:
    num = fmt_dec(val, digits, lang)
    return f"{num} %" if lang == "de" else f"{num}%"


def save_all(fig: plt.Figure, filename: str, lang: str) -> None:
    for d in dest_dirs(lang):
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / filename, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    fc: str = "#eef6fa",
    ec: str = PETROL,
    tc: str = DARK,
    fontsize: float = 9.0,
    bold: bool = False,
    lw: float = 1.4,
    ls: str = "-",
) -> None:
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight="bold" if bold else "normal",
        color=tc,
        zorder=4,
    )


def draw_arrow(
    ax: plt.Axes,
    p1: tuple[float, float],
    p2: tuple[float, float],
    color: str = MUTED,
    lw: float = 1.5,
    ls: str = "-",
    rad: float = 0.0,
) -> None:
    ax.annotate(
        "",
        xy=p2,
        xytext=p1,
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.25,head_length=0.35",
            color=color,
            lw=lw,
            ls=ls,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=2,
    )


def sync_e2_kohl_test_pyramid(lang: str) -> None:
    """Sync original English Figure 2 from Kohl et al. (2026) (§ 51 UrhG)."""
    src = ROOT / "assets" / "figures" / "anhang-e2-kohl-test-pyramid.png"
    if not src.exists():
        raise FileNotFoundError(f"Missing source figure: {src}")
    for d in dest_dirs(lang):
        d.mkdir(parents=True, exist_ok=True)
        dst = d / "anhang-e2-kohl-test-pyramid.png"
        if dst.resolve() != src.resolve():
            shutil.copy2(src, dst)


def make_e1_titanic_eda(lang: str) -> None:
    L = {
        "de": {
            "women": "Frauen",
            "men": "Männer",
            "overall": "Gesamtschnitt ({pct})",
            "classes": ["1. Klasse", "2. Klasse", "3. Klasse"],
            "ylabel_a": "Überlebensrate (%)",
            "title_a": "A) Überlebensrate nach Geschlecht × Passagierklasse",
            "died": "Verstorben (n={n}, Median {med} J.)",
            "surv": "Überlebt (n={n}, Median {med} J.)",
            "kids": "Kinder (< 10 J.):\nüberproportional\ngerettet (Master)",
            "xlabel_b": "Alter (Jahre, 263 fehlende Werte ausgeblendet)",
            "ylabel_b": "Anzahl Passagiere",
            "title_b": "B) Altersverteilung: Überlebende vs. Verstorbene",
        },
        "en": {
            "women": "Women",
            "men": "Men",
            "overall": "Overall avg. ({pct})",
            "classes": ["1st Class", "2nd Class", "3rd Class"],
            "ylabel_a": "Survival Rate (%)",
            "title_a": "A) Survival Rate by Sex × Passenger Class",
            "died": "Deceased (n={n}, median {med} yrs)",
            "surv": "Survived (n={n}, median {med} yrs)",
            "kids": "Children (< 10 yrs):\ndisproportionately\nrescued (Master)",
            "xlabel_b": "Age (years, 263 missing values omitted)",
            "ylabel_b": "Number of Passengers",
            "title_b": "B) Age Distribution: Survivors vs. Fatalities",
        },
    }[lang]

    df = pd.read_csv(ROOT / "datasets" / "titanic3.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    # Panel A: Survival rate by sex × pclass with sample sizes
    ax = axes[0]
    grp = (
        df.groupby(["pclass", "sex"])["survived"]
        .agg(["mean", "count"])
        .unstack("sex")
    )
    classes = [1, 2, 3]
    x = np.arange(len(classes))
    w = 0.36

    f_rates = [grp.loc[c, ("mean", "female")] * 100 for c in classes]
    f_counts = [int(grp.loc[c, ("count", "female")]) for c in classes]
    m_rates = [grp.loc[c, ("mean", "male")] * 100 for c in classes]
    m_counts = [int(grp.loc[c, ("count", "male")]) for c in classes]

    bars_f = ax.bar(x - w / 2, f_rates, width=w, color=PETROL, edgecolor="white", linewidth=1.1, label=L["women"], zorder=3)
    bars_m = ax.bar(x + w / 2, m_rates, width=w, color=CYAN, edgecolor="white", linewidth=1.1, label=L["men"], zorder=3)

    for bar, rate, cnt in zip(bars_f, f_rates, f_counts):
        lbl = fmt_pct(rate, 1, lang) + f"\n(n={cnt})"
        ax.text(bar.get_x() + bar.get_width() / 2, rate + 1.8, lbl, ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=DARK)
    for bar, rate, cnt in zip(bars_m, m_rates, m_counts):
        lbl = fmt_pct(rate, 1, lang) + f"\n(n={cnt})"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            rate + 1.8,
            lbl,
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color=DARK,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82),
            zorder=5,
        )

    overall = df["survived"].mean() * 100
    ax.axhline(overall, color=VIOLET, linestyle="--", linewidth=1.3, zorder=2, label=L["overall"].format(pct=fmt_pct(overall, 1, lang)))
    ax.set_xticks(x)
    ax.set_xticklabels(L["classes"], fontsize=9.2, color=DARK)
    ax.set_ylim(0, 115)
    ax.set_ylabel(L["ylabel_a"], fontsize=9.2, color=DARK)
    ax.set_title(L["title_a"], fontsize=10.0, fontweight="bold", color=DARK, pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4, color=BORDER, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white", edgecolor=BORDER)

    # Panel B: Age distribution survivors vs. fatalities
    ax = axes[1]
    age_surv = df.loc[df["survived"] == 1, "age"].dropna()
    age_died = df.loc[df["survived"] == 0, "age"].dropna()
    bins = np.arange(0, 85, 5)
    ax.hist(age_died, bins=bins, color=SLATE, alpha=0.55, edgecolor="white", linewidth=0.9, label=L["died"].format(n=len(age_died), med=f"{age_died.median():.0f}"), zorder=2)
    ax.hist(age_surv, bins=bins, color=GREEN, alpha=0.68, edgecolor="white", linewidth=0.9, label=L["surv"].format(n=len(age_surv), med=f"{age_surv.median():.0f}"), zorder=3)
    ax.axvline(age_surv.median(), color=GREEN, linestyle="--", linewidth=1.5, zorder=4)
    ax.axvline(age_died.median(), color=DARK, linestyle=":", linewidth=1.5, zorder=4)
    ax.annotate(
        L["kids"],
        xy=(2.8, 35),
        xytext=(1.5, 82),
        arrowprops=dict(arrowstyle="->", color=PETROL, lw=1.4),
        fontsize=8.1,
        fontweight="bold",
        color=PETROL,
        bbox=dict(boxstyle="round,pad=0.25", fc="#eef6fa", ec=PETROL, lw=0.9),
        zorder=5,
    )
    ax.set_xlabel(L["xlabel_b"], fontsize=9.2, color=DARK)
    ax.set_ylabel(L["ylabel_b"], fontsize=9.2, color=DARK)
    ax.set_title(L["title_b"], fontsize=10.0, fontweight="bold", color=DARK, pad=8)
    ax.set_xlim(0, 82)
    ax.grid(axis="y", linestyle="--", alpha=0.4, color=BORDER, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", edgecolor=BORDER)

    fig.tight_layout()
    save_all(fig, "anhang-e1-titanic-eda.png", lang)


def make_e2_otel_waterfall(lang: str) -> None:
    if lang == "de":
        spans = [
            ("agent.research (Root-Span)", 0.00, 4.82, PETROL, "4,82 s | 2.967 Tok | OK"),
            ("  1. gen_ai.chat (Planung)", 0.05, 0.84, SLATE, "0,84 s | TTFT 0,21 s | 580→42 Tok"),
            ("  2. gen_ai.execute_tool (search_openalex)", 0.91, 0.62, CYAN, "0,62 s | UNTRUSTED_TEXT"),
            ("  3. gen_ai.chat (Synthese + Wiki-Write)", 1.56, 1.74, SLATE, "1,74 s | 1.420→310 Tok"),
            ("  4. subagent.verifier (isolierter Kontext)", 3.31, 1.47, GREEN, "1,47 s | 520→95 Tok | BELEGT"),
            ("      4a. guardrail.citation_audit (Code)", 3.32, 0.04, VIOLET, "0,04 s | 0 Tok | PASS"),
            ("      4b. execute_tool (verify_doi_openalex)", 3.72, 0.46, CYAN, "0,46 s | DOI 200 OK"),
        ]
        xlabel = "Verstrichene Zeit im Request (OpenTelemetry Trace-Timeline)"
        title = "OpenTelemetry Trace-Waterfall eines Agenten-Laufs (Beispiel-Struktur für wiki_research_agent)"
        legend_labels = [
            "Root-Span (Request)",
            "LLM-Inferenz (gen_ai.chat)",
            "Tool-Aufruf (execute_tool)",
            "Deterministischer Guardrail",
            "Isolierter Sub-Agent",
        ]
    else:
        spans = [
            ("agent.research (root span)", 0.00, 4.82, PETROL, "4.82 s | 2,967 tok | OK"),
            ("  1. gen_ai.chat (planning)", 0.05, 0.84, SLATE, "0.84 s | TTFT 0.21 s | 580→42 tok"),
            ("  2. gen_ai.execute_tool (search_openalex)", 0.91, 0.62, CYAN, "0.62 s | UNTRUSTED_TEXT"),
            ("  3. gen_ai.chat (synthesis + wiki write)", 1.56, 1.74, SLATE, "1.74 s | 1,420→310 tok"),
            ("  4. subagent.verifier (isolated context)", 3.31, 1.47, GREEN, "1.47 s | 520→95 tok | SUPPORTED"),
            ("      4a. guardrail.citation_audit (code)", 3.32, 0.04, VIOLET, "0.04 s | 0 tok | PASS"),
            ("      4b. execute_tool (verify_doi_openalex)", 3.72, 0.46, CYAN, "0.46 s | DOI 200 OK"),
        ]
        xlabel = "Elapsed request time (OpenTelemetry trace timeline)"
        title = "OpenTelemetry Trace Waterfall of an Agent Run (Illustrative Structure for wiki_research_agent)"
        legend_labels = [
            "Root span (request)",
            "LLM inference (gen_ai.chat)",
            "Tool call (execute_tool)",
            "Deterministic guardrail",
            "Isolated sub-agent",
        ]

    fig, ax = plt.subplots(figsize=(12.2, 5.1))
    y_pos = np.arange(len(spans))[::-1]
    for y, (label, start, dur, color, meta) in zip(y_pos, spans):
        bar_w = max(dur, 0.07)
        ax.barh(y, bar_w, left=start, height=0.56, color=color, edgecolor="white", linewidth=1.0, zorder=3)
        ax.text(
            start + bar_w + 0.08,
            y,
            meta,
            va="center",
            ha="left",
            fontsize=8.3,
            color=DARK,
            fontweight="bold" if y == len(spans) - 1 else "normal",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([s[0] for s in spans], fontsize=8.8, family="monospace", color=DARK)
    ax.set_xlim(0, 7.8 if lang == "en" else 7.6)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["0 s", "1 s", "2 s", "3 s", "4 s", "5 s"], fontsize=9.0)
    ax.set_xlabel(xlabel, fontsize=9.5, color=DARK)
    ax.set_title(title, fontsize=11.0, fontweight="bold", color=DARK, pad=12)
    ax.grid(axis="x", linestyle="--", alpha=0.45, color=BORDER, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_colors = [PETROL, SLATE, CYAN, VIOLET, GREEN]
    legend_items = [patches.Patch(color=c, label=lbl) for c, lbl in zip(legend_colors, legend_labels)]
    ax.legend(handles=legend_items, loc="lower left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.0)
    fig.tight_layout()
    save_all(fig, "anhang-e2-otel-trace-waterfall.png", lang)


def make_f01_recursive_depth(lang: str) -> None:
    L = {
        "de": {
            "titles": [
                "A) Standard-Transformer\n(feste Tiefe L für jedes Token)",
                "B) Explizites Reasoning (CoT / RLVR)\n(Denken über lange Token-Ketten)",
                "C) Recursive / Looped Transformer\n(variable Tiefe im Vektorraum)",
            ],
            "a_in": "Eingabe-Token (egal ob leicht/schwer)",
            "a_block": "Block {i} (eigene Gewichte $W_{i}$)",
            "a_out": "Nächstes Token (Ausgabe)",
            "a_note": "Nachteil: „und“ kostet gleich viel wie ein Beweis",
            "b_in": "Frage / schweres Problem",
            "b_mid": "Diskreter Text-Engpaß:\njeder Gedanke → 1 Token → neuer Pass",
            "b_out": "Antwort (gut lesbar, aber teuer)",
            "c_in": "Eingabe-Embedding (Startzustand $h_0$)",
            "c_core": "Geteilter Kernblock\n(feste Parameter $W$)\n\nLatenter Zustand $h_r$",
            "c_loop": "r Schleifen\n(z. B. r=2\noder r=32)",
            "c_out": "Nächstes Token (Ausgabe)",
            "c_note": "Trade-off: kompakt & tief, aber schwer prüfbar",
        },
        "en": {
            "titles": [
                "A) Standard Transformer\n(fixed depth L for every token)",
                "B) Explicit Reasoning (CoT / RLVR)\n(reasoning via long token chains)",
                "C) Recursive / Looped Transformer\n(variable depth in vector space)",
            ],
            "a_in": "Input token (easy or hard alike)",
            "a_block": "Block {i} (own weights $W_{i}$)",
            "a_out": "Next token (output)",
            "a_note": "Drawback: \"and\" costs as much as a proof",
            "b_in": "Question / hard problem",
            "b_mid": "Discrete text bottleneck:\neach thought → 1 token → new pass",
            "b_out": "Answer (readable, but costly)",
            "c_in": "Input embedding (initial state $h_0$)",
            "c_core": "Shared core block\n(fixed parameters $W$)\n\nLatent state $h_r$",
            "c_loop": "r loops\n(e.g., r=2\nor r=32)",
            "c_out": "Next token (output)",
            "c_note": "Trade-off: compact & deep, but hard to inspect",
        },
    }[lang]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.7))
    for ax, title in zip(axes, L["titles"]):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.set_title(title, fontsize=9.8, fontweight="bold", color=DARK, pad=8)

    # Panel A: Standard fixed depth
    ax = axes[0]
    draw_box(ax, 1.5, 0.6, 7.0, 1.0, L["a_in"], fc="#f1f5f9", ec=SLATE, fontsize=8.3)
    for i, y in enumerate([2.3, 3.8, 5.3, 6.8], 1):
        draw_box(ax, 2.0, y, 6.0, 0.95, L["a_block"].format(i=i), fc="#e6f2f7", ec=PETROL, fontsize=8.4)
        draw_arrow(ax, (5.0, y - 0.55 if i > 1 else 1.65), (5.0, y - 0.05), color=PETROL)
    draw_box(ax, 2.0, 8.4, 6.0, 0.95, L["a_out"], fc="#dcfce7", ec=GREEN, fontsize=8.5, bold=True)
    draw_arrow(ax, (5.0, 7.8), (5.0, 8.35), color=GREEN)
    ax.text(5.0, 0.05, L["a_note"], ha="center", fontsize=8.0, color=RED, style="italic")

    # Panel B: Explicit CoT
    ax = axes[1]
    draw_box(ax, 1.0, 7.6, 8.0, 1.1, L["b_in"], fc="#f1f5f9", ec=SLATE, fontsize=8.5)
    for x, lbl in [(0.6, "Tok 1"), (3.0, "Tok 2"), (5.4, "Tok 3"), (7.8, "...")]:
        draw_box(ax, x, 4.7, 1.9, 1.1, lbl, fc="#e6f2f7", ec=CYAN, fontsize=8.2)
    draw_arrow(ax, (5.0, 7.55), (1.55, 5.85), color=SLATE)
    draw_arrow(ax, (2.55, 5.25), (2.95, 5.25), color=PETROL)
    draw_arrow(ax, (4.95, 5.25), (5.35, 5.25), color=PETROL)
    draw_arrow(ax, (7.35, 5.25), (7.75, 5.25), color=PETROL)
    draw_box(ax, 1.2, 2.6, 7.6, 1.2, L["b_mid"], fc="#fef2f2", ec=RED, tc=RED, fontsize=8.2)
    draw_arrow(ax, (5.0, 4.65), (5.0, 3.85), color=RED)
    draw_box(ax, 1.8, 0.8, 6.4, 1.0, L["b_out"], fc="#dcfce7", ec=GREEN, fontsize=8.4, bold=True)
    draw_arrow(ax, (5.0, 2.55), (5.0, 1.85), color=GREEN)

    # Panel C: Looped / Recurrent Depth
    ax = axes[2]
    draw_box(ax, 1.5, 0.8, 7.0, 1.0, L["c_in"], fc="#f1f5f9", ec=SLATE, fontsize=8.3)
    draw_box(ax, 1.6, 3.8, 5.4, 2.2, L["c_core"], fc="#ede9fe", ec=VIOLET, tc=DARK, fontsize=8.6, bold=True, lw=1.8)
    draw_arrow(ax, (4.3, 1.85), (4.3, 3.75), color=PETROL)
    draw_arrow(ax, (7.05, 5.55), (7.05, 4.25), color=VIOLET, lw=2.0, rad=-0.95)
    ax.text(8.72, 4.9, L["c_loop"], ha="center", va="center", fontsize=8.1, color=VIOLET, fontweight="bold")
    draw_box(ax, 1.6, 7.8, 5.4, 1.1, L["c_out"], fc="#dcfce7", ec=GREEN, fontsize=8.5, bold=True)
    draw_arrow(ax, (4.3, 6.05), (4.3, 7.75), color=GREEN)
    ax.text(5.0, 0.05, L["c_note"], ha="center", fontsize=8.0, color=MUTED, style="italic")

    fig.tight_layout()
    save_all(fig, "anhang-f-01-recursive-depth.png", lang)


def make_f02_causal_ml(lang: str) -> None:
    L = {
        "de": {
            "t_a": "A) Kausaler Graph (DAG): Warum Korrelation täuscht",
            "conf": "Confounder Z\n(z. B. Fallschwere /\nKaufbereitschaft)",
            "treat": "Behandlung T\n(z. B. Therapie\noder Rabatt)",
            "out": "Ergebnis Y\n(z. B. Heilung\noder Umsatz)",
            "coll": "Collider C\n(NICHT konditionieren!)",
            "ce": "Kausaler\nEffekt",
            "spur": "Scheinkorrelation über Z verzerrt naive ML-Vorhersagen",
            "t_b": "B) Double / Debiased Machine Learning (DML)",
            "zbox": "Störfaktoren $Z$\n(hohe Dimension)",
            "m1": "ML-Modell 1 (Cross-Fit)\nschätzt Behandlung " + r"$\hat{T}(Z)$",
            "m2": "ML-Modell 2 (Cross-Fit)\nschätzt Ergebnis " + r"$\hat{Y}(Z)$",
            "r1": r"Residuum $\tilde{T} = T - \hat{T}(Z)$" + "\n($Z$ herausgerechnet)",
            "r2": r"Residuum $\tilde{Y} = Y - \hat{Y}(Z)$" + "\n($Z$ herausgerechnet)",
            "reg": r"Regression von $\tilde{Y}$ auf $\tilde{T}$  $\rightarrow$  unverzerrter Effekt $\hat{\theta}$",
        },
        "en": {
            "t_a": "A) Causal Graph (DAG): Why Correlation Misleads",
            "conf": "Confounder Z\n(e.g., severity /\npurchase intent)",
            "treat": "Treatment T\n(e.g., therapy\nor discount)",
            "out": "Outcome Y\n(e.g., recovery\nor revenue)",
            "coll": "Collider C\n(do NOT condition!)",
            "ce": "Causal\neffect",
            "spur": "Spurious correlation via Z biases naive ML predictions",
            "t_b": "B) Double / Debiased Machine Learning (DML)",
            "zbox": "Confounders $Z$\n(high-dimensional)",
            "m1": "ML Model 1 (Cross-Fit)\nestimates treatment " + r"$\hat{T}(Z)$",
            "m2": "ML Model 2 (Cross-Fit)\nestimates outcome " + r"$\hat{Y}(Z)$",
            "r1": r"Residual $\tilde{T} = T - \hat{T}(Z)$" + "\n($Z$ partialed out)",
            "r2": r"Residual $\tilde{Y} = Y - \hat{Y}(Z)$" + "\n($Z$ partialed out)",
            "reg": r"Regression of $\tilde{Y}$ on $\tilde{T}$  $\rightarrow$  unbiased effect $\hat{\theta}$",
        },
    }[lang]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

    # Left: DAG with Confounder & Collider
    ax = axes[0]
    ax.set_title(L["t_a"], fontsize=10.2, fontweight="bold", color=DARK, pad=8)
    draw_box(ax, 3.1, 7.3, 3.8, 1.4, L["conf"], fc="#fef2f2", ec=RED, tc=RED, fontsize=8.5, bold=True)
    draw_box(ax, 0.4, 3.8, 3.3, 1.5, L["treat"], fc="#e6f2f7", ec=PETROL, fontsize=8.6, bold=True)
    draw_box(ax, 6.3, 3.8, 3.3, 1.5, L["out"], fc="#dcfce7", ec=GREEN, fontsize=8.6, bold=True)
    draw_box(ax, 3.1, 0.7, 3.8, 1.3, L["coll"], fc="#fff7ed", ec=RED, tc=RED, fontsize=8.2, ls="--")

    draw_arrow(ax, (4.2, 7.25), (2.2, 5.38), color=RED, lw=1.8, ls="--")
    draw_arrow(ax, (5.8, 7.25), (7.8, 5.38), color=RED, lw=1.8, ls="--")
    draw_arrow(ax, (3.75, 4.55), (6.25, 4.55), color=PETROL, lw=2.3)
    ax.text(5.0, 5.12, L["ce"], ha="center", va="center", fontsize=8.2, fontweight="bold", color=PETROL)
    ax.text(5.0, 4.10, r"$P(Y \mid do(T))$", ha="center", fontsize=8.2, color=PETROL)

    draw_arrow(ax, (2.2, 3.75), (4.2, 2.05), color=MUTED, lw=1.3)
    draw_arrow(ax, (7.8, 3.75), (5.8, 2.05), color=MUTED, lw=1.3)
    ax.text(5.0, 9.25, L["spur"], ha="center", fontsize=8.2, color=RED, style="italic")

    # Right: Double / Debiased ML (DML)
    ax = axes[1]
    ax.set_title(L["t_b"], fontsize=10.2, fontweight="bold", color=DARK, pad=8)
    draw_box(ax, 3.2, 8.0, 3.6, 1.2, L["zbox"], fc="#f1f5f9", ec=SLATE, fontsize=8.5, bold=True)
    draw_box(ax, 0.5, 5.2, 4.0, 1.4, L["m1"], fc="#e6f2f7", ec=PETROL, fontsize=8.3)
    draw_box(ax, 5.5, 5.2, 4.0, 1.4, L["m2"], fc="#e6f2f7", ec=PETROL, fontsize=8.3)
    draw_box(ax, 0.5, 2.7, 4.0, 1.3, L["r1"], fc="#ede9fe", ec=VIOLET, fontsize=8.3)
    draw_box(ax, 5.5, 2.7, 4.0, 1.3, L["r2"], fc="#ede9fe", ec=VIOLET, fontsize=8.3)
    draw_box(ax, 1.6, 0.5, 6.8, 1.2, L["reg"], fc="#dcfce7", ec=GREEN, fontsize=8.5, bold=True)

    draw_arrow(ax, (4.3, 7.95), (2.6, 6.65), color=SLATE)
    draw_arrow(ax, (5.7, 7.95), (7.4, 6.65), color=SLATE)
    draw_arrow(ax, (2.5, 5.15), (2.5, 4.05), color=VIOLET)
    draw_arrow(ax, (7.5, 5.15), (7.5, 4.05), color=VIOLET)
    draw_arrow(ax, (3.2, 2.65), (4.4, 1.75), color=GREEN, lw=1.8)
    draw_arrow(ax, (6.8, 2.65), (5.6, 1.75), color=GREEN, lw=1.8)

    fig.tight_layout()
    save_all(fig, "anhang-f-02-causal-ml-dag.png", lang)


def make_f03_world_models(lang: str) -> None:
    L = {
        "de": {
            "title": "World Models: Pixel-Rekonstruktion vs. Latente Vorhersage (PMAX → JEPA / V-JEPA 2) & paralleler VLA-Pfad",
            "l1": "1) Generatives Pixel-Modell (Video-Rekonstruktion)",
            "l1_b1": "Video-Kontext\n$x_t$ (Pixel)",
            "l1_b2": "Encoder + Prädiktor",
            "l1_b3": "Pixel-Decoder",
            "l1_b4": r"Alle künftigen Pixel $\hat{x}_{t+1}$" + "\n(Blätter, Schatten, Rauschen!)",
            "l2": "2) Vorhersage im abstrakten Repräsentationsraum (PMAX → JEPA / V-JEPA 2)",
            "l2_b1": "Kontext $x_t$\n(Kamera/Video)",
            "l2_b2": "Encoder $E_x$\n" + r"$\rightarrow s_t$",
            "l2_b3": "Latent-Prädiktor\n" + r"$P(s_t, a_t) \rightarrow \hat{s}_{t+\Delta}$",
            "l2_act": "Aktion $a_t$ / Ziel\n(Planung im Kopf)",
            "l2_cmp": "Vergleich im\nLatent Space\n" + r"$\|\hat{s} - s_{t+\Delta}\|$",
            "l2_tgt": "Ziel-Encoder $E_y$\n" + r"(aus $x_{t+\Delta}$)",
            "l2_mpc": "Planer\n(MPC im Latent Space)\n→ optimale Aktion $a_t$",
            "l2_note": "Anti-Kollaps-Regel verhindert triviale Konstant-Lösung",
            "l3": "3) Paralleler Pfad: Vision-Language-Action-Modell (VLA, z. B. π₀ mit Flow Matching)",
            "l3_b1": "Kamera-Bilder +\nSprachbefehl (Aufgabe)",
            "l3_b2": "Vortrainiertes VLM-Backbone\n(Semantik & Weltwissen)",
            "l3_b3": "Flow-Matching-Kopf\n(VLA π₀)",
            "l3_b4": "Glatte Motor-Trajektorien\n→ Roboter-Aktoren",
        },
        "en": {
            "title": "World Models: Pixel Reconstruction vs. Latent Prediction (PMAX → JEPA / V-JEPA 2) & Parallel VLA Path",
            "l1": "1) Generative Pixel Model (Video Reconstruction)",
            "l1_b1": "Video context\n$x_t$ (pixels)",
            "l1_b2": "Encoder + Predictor",
            "l1_b3": "Pixel Decoder",
            "l1_b4": r"All future pixels $\hat{x}_{t+1}$" + "\n(leaves, shadows, noise!)",
            "l2": "2) Prediction in Abstract Representation Space (PMAX → JEPA / V-JEPA 2)",
            "l2_b1": "Context $x_t$\n(camera/video)",
            "l2_b2": "Encoder $E_x$\n" + r"$\rightarrow s_t$",
            "l2_b3": "Latent Predictor\n" + r"$P(s_t, a_t) \rightarrow \hat{s}_{t+\Delta}$",
            "l2_act": "Action $a_t$ / Goal\n(mental planning)",
            "l2_cmp": "Comparison in\nLatent Space\n" + r"$\|\hat{s} - s_{t+\Delta}\|$",
            "l2_tgt": "Target Encoder $E_y$\n" + r"(from $x_{t+\Delta}$)",
            "l2_mpc": "Planner\n(MPC in latent space)\n→ optimal action $a_t$",
            "l2_note": "Anti-collapse constraint prevents trivial constant solution",
            "l3": "3) Parallel Path: Vision-Language-Action Model (VLA, e.g., π₀ with Flow Matching)",
            "l3_b1": "Camera frames +\nlanguage instruction (task)",
            "l3_b2": "Pre-trained VLM Backbone\n(semantics & world knowledge)",
            "l3_b3": "Flow Matching Head\n(VLA π₀)",
            "l3_b4": "Smooth motor trajectories\n→ robot actuators",
        },
    }[lang]

    fig, ax = plt.subplots(figsize=(12.2, 6.4))
    ax.set_xlim(0, 14.2)
    ax.set_ylim(0, 10.4)
    ax.axis("off")
    ax.set_title(L["title"], fontsize=10.4, fontweight="bold", color=DARK, pad=10)

    # Top lane: Generative Pixel Prediction (Bottleneck)
    ax.text(0.2, 9.65, L["l1"], fontsize=9.3, fontweight="bold", color=RED)
    draw_box(ax, 0.2, 7.9, 2.3, 1.3, L["l1_b1"], fc="#f1f5f9", ec=SLATE, fontsize=8.5)
    draw_box(ax, 3.2, 7.9, 2.7, 1.3, L["l1_b2"], fc="#e6f2f7", ec=SLATE, fontsize=8.5)
    draw_box(ax, 6.6, 7.9, 2.6, 1.3, L["l1_b3"], fc="#fef2f2", ec=RED, tc=RED, fontsize=8.5)
    draw_box(ax, 9.9, 7.9, 4.0, 1.3, L["l1_b4"], fc="#fef2f2", ec=RED, tc=RED, fontsize=8.3, bold=True)
    draw_arrow(ax, (2.55, 8.55), (3.15, 8.55), color=SLATE)
    draw_arrow(ax, (5.95, 8.55), (6.55, 8.55), color=RED)
    draw_arrow(ax, (9.25, 8.55), (9.85, 8.55), color=RED)

    # Divider 1
    ax.plot([0.2, 13.9], [7.25, 7.25], color=BORDER, linestyle="--", linewidth=1.0)

    # Middle lane: PMAX / JEPA Latent Space -> MPC Planner
    ax.text(0.2, 6.65, L["l2"], fontsize=9.3, fontweight="bold", color=PETROL)
    draw_box(ax, 0.2, 4.85, 2.0, 1.2, L["l2_b1"], fc="#f1f5f9", ec=PETROL, fontsize=8.2)
    draw_box(ax, 2.75, 4.85, 1.95, 1.2, L["l2_b2"], fc="#e6f2f7", ec=PETROL, fontsize=8.4, bold=True)
    draw_box(ax, 5.25, 4.85, 2.45, 1.2, L["l2_b3"], fc="#ede9fe", ec=VIOLET, fontsize=8.2, bold=True)
    draw_box(ax, 5.25, 3.05, 2.45, 1.05, L["l2_act"], fc="#e0f2fe", ec=CYAN, fontsize=8.1)
    draw_box(ax, 8.3, 4.85, 2.25, 1.2, L["l2_cmp"], fc="#dcfce7", ec=GREEN, fontsize=8.1, bold=True)
    draw_box(ax, 8.3, 3.05, 2.25, 1.05, L["l2_tgt"], fc="#f1f5f9", ec=SLATE, fontsize=8.1)
    draw_box(ax, 11.15, 4.45, 2.75, 1.8, L["l2_mpc"], fc="#e6f2f7", ec=PETROL, fontsize=8.2, bold=True)

    draw_arrow(ax, (2.25, 5.45), (2.7, 5.45), color=PETROL)
    draw_arrow(ax, (4.75, 5.45), (5.2, 5.45), color=PETROL)
    draw_arrow(ax, (6.47, 4.15), (6.47, 4.8), color=CYAN)
    draw_arrow(ax, (7.75, 5.45), (8.25, 5.45), color=GREEN, lw=1.8)
    draw_arrow(ax, (9.42, 4.15), (9.42, 4.8), color=SLATE)
    draw_arrow(ax, (10.6, 5.35), (11.1, 5.35), color=PETROL, lw=1.8)
    ax.text(9.42, 2.68, L["l2_note"], ha="center", fontsize=7.8, color=VIOLET, style="italic")

    # Divider 2
    ax.plot([0.2, 13.9], [2.25, 2.25], color=BORDER, linestyle=":", linewidth=1.1)

    # Bottom lane: Parallel VLA path (pi_0, Flow Matching)
    ax.text(0.2, 1.72, L["l3"], fontsize=9.3, fontweight="bold", color=VIOLET)
    draw_box(ax, 0.2, 0.25, 3.1, 1.15, L["l3_b1"], fc="#f1f5f9", ec=SLATE, fontsize=8.3)
    draw_box(ax, 4.0, 0.25, 3.2, 1.15, L["l3_b2"], fc="#ede9fe", ec=VIOLET, fontsize=8.3, bold=True)
    draw_box(ax, 7.9, 0.25, 2.8, 1.15, L["l3_b3"], fc="#e6f2f7", ec=PETROL, fontsize=8.3, bold=True)
    draw_box(ax, 11.35, 0.25, 2.55, 1.15, L["l3_b4"], fc="#dcfce7", ec=GREEN, fontsize=8.2, bold=True)

    draw_arrow(ax, (3.35, 0.82), (3.95, 0.82), color=VIOLET)
    draw_arrow(ax, (7.25, 0.82), (7.85, 0.82), color=PETROL, lw=1.8)
    draw_arrow(ax, (10.75, 0.82), (11.3, 0.82), color=GREEN, lw=1.8)

    fig.tight_layout()
    save_all(fig, "anhang-f-03-world-models-jepa.png", lang)


def make_f04_mech_interp_oversight(lang: str) -> None:
    L = {
        "de": {
            "t_a": "A) Mechanistische Interpretierbarkeit (SAE & Attribution Graphs)",
            "prompt": "Prompt: „Die Hauptstadt des Bundesstaats mit Dallas ist ...“",
            "raw": "Rohe Neuronen\n(polysemantisch:\nviele Konzepte gemischt)",
            "sae": "Sparse Autoencoder / Transcoder\nzerlegt in interpretierbare\nEinzelmerkmale (Features)",
            "f1": "Feature:\n„Stadt Dallas“",
            "f2": "Zwischen-Feature:\n„Bundesstaat Texas“",
            "f3": "Ausgabe-Logit:\n„Austin“",
            "note": "Kausaler Schaltkreis-Nachweis:\nGezieltes Eingreifen auf „Texas“ ändert die Ausgabe vorhersagbar.",
            "xlabels": ["Klein\n(Lehrer)", "Mittel", "Groß", "Sehr groß\n(Schüler)"],
            "leg_ceil": "Obergrenze (voll überwacht / Gold-Labels)",
            "leg_imp": "Stark + Konfidenz-Verlust / Verifier",
            "leg_naive": "Stark nur mit schwachen Lehrer-Labels",
            "leg_weak": "Leistung des schwachen Aufsehers",
            "gap": "Verbleibende\nAufsichts-\nLücke",
            "ylabel": "Aufgabengüte (schematisch, zur Illustration)",
            "t_b": "B) Scalable Oversight: Weak-to-Strong Generalization",
        },
        "en": {
            "t_a": "A) Mechanistic Interpretability (SAE & Attribution Graphs)",
            "prompt": "Prompt: \"The capital of the state containing Dallas is ...\"",
            "raw": "Raw neurons\n(polysemantic:\nmany concepts mixed)",
            "sae": "Sparse Autoencoder / Transcoder\ndecomposes into interpretable\nsingle features",
            "f1": "Feature:\n\"City of Dallas\"",
            "f2": "Intermediate feature:\n\"State of Texas\"",
            "f3": "Output logit:\n\"Austin\"",
            "note": "Causal circuit evidence:\nTargeted intervention on \"Texas\" predictably changes the output.",
            "xlabels": ["Small\n(teacher)", "Medium", "Large", "Very large\n(student)"],
            "leg_ceil": "Ceiling (fully supervised / gold labels)",
            "leg_imp": "Strong + confidence loss / verifier",
            "leg_naive": "Strong trained only on weak teacher labels",
            "leg_weak": "Weak supervisor performance",
            "gap": "Remaining\noversight\ngap",
            "ylabel": "Task performance (schematic, illustrative)",
            "t_b": "B) Scalable Oversight: Weak-to-Strong Generalization",
        },
    }[lang]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left: Attribution Graph / SAE concept
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title(L["t_a"], fontsize=9.8, fontweight="bold", color=DARK, pad=8)
    draw_box(ax, 0.4, 7.6, 9.2, 1.3, L["prompt"], fc="#f1f5f9", ec=SLATE, fontsize=8.5, bold=True)
    draw_box(ax, 0.4, 5.1, 3.6, 1.4, L["raw"], fc="#fef2f2", ec=RED, tc=RED, fontsize=8.1)
    draw_box(ax, 5.2, 5.1, 4.4, 1.4, L["sae"], fc="#ede9fe", ec=VIOLET, fontsize=8.2, bold=True)
    draw_arrow(ax, (4.05, 5.8), (5.15, 5.8), color=VIOLET, lw=1.8)
    draw_arrow(ax, (2.2, 7.55), (2.2, 6.55), color=SLATE)

    draw_box(ax, 0.5, 2.3, 2.5, 1.2, L["f1"], fc="#e6f2f7", ec=PETROL, fontsize=8.3)
    draw_box(ax, 3.75, 2.3, 2.5, 1.2, L["f2"], fc="#e6f2f7", ec=CYAN, fontsize=8.3, bold=True)
    draw_box(ax, 7.0, 2.3, 2.5, 1.2, L["f3"], fc="#dcfce7", ec=GREEN, fontsize=8.4, bold=True)
    draw_arrow(ax, (7.4, 5.05), (5.0, 3.55), color=VIOLET)
    draw_arrow(ax, (3.05, 2.9), (3.7, 2.9), color=PETROL, lw=1.8)
    draw_arrow(ax, (6.3, 2.9), (6.95, 2.9), color=GREEN, lw=1.8)
    ax.text(5.0, 0.7, L["note"], ha="center", fontsize=8.0, color=MUTED, style="italic")

    # Right: Weak-to-Strong schematic curve (explicitly labeled as illustration)
    ax = axes[1]
    x = np.array([1, 2, 3, 4])
    ceiling = np.array([0.55, 0.70, 0.84, 0.94])
    naive = np.array([0.55, 0.63, 0.69, 0.73])
    improved = np.array([0.55, 0.67, 0.78, 0.86])

    ax.plot(x, ceiling, marker="o", color=GREEN, lw=2.2, label=L["leg_ceil"])
    ax.plot(x, improved, marker="s", color=PETROL, lw=2.2, label=L["leg_imp"])
    ax.plot(x, naive, marker="^", color=SLATE, lw=2.0, linestyle="--", label=L["leg_naive"])
    ax.axhline(0.55, color=MUTED, linestyle=":", lw=1.2, label=L["leg_weak"])

    # Highlight remaining alignment gap in red (strict Red Protocol!)
    ax.annotate(
        "",
        xy=(4.12, 0.935),
        xytext=(4.12, 0.735),
        arrowprops=dict(arrowstyle="<->", color=RED, lw=2.0),
    )
    ax.text(4.20, 0.835, L["gap"], ha="left", va="center", fontsize=8.0, color=RED, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(L["xlabels"], fontsize=8.6)
    ax.set_xlim(0.8, 4.92)
    ax.set_ylim(0.48, 1.02)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda val, _: fmt_dec(val, 1, lang)))
    ax.set_ylabel(L["ylabel"], fontsize=9.0, color=DARK)
    ax.set_title(L["t_b"], fontsize=9.8, fontweight="bold", color=DARK, pad=8)
    ax.grid(True, linestyle="--", alpha=0.4, color=BORDER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="white", edgecolor=BORDER)

    fig.tight_layout()
    save_all(fig, "anhang-f-04-mech-interp-oversight.png", lang)


def make_f05_efficiency_scaling(lang: str) -> None:
    L = {
        "de": {
            "leg_quad": r"Standard-Attention $\mathcal{O}(n^2)$ (Engpaß)",
            "leg_lin": r"Mamba / xLSTM $\mathcal{O}(n)$ (linear)",
            "xlabel_a": "Kontextlänge n (Tokens)",
            "ylabel_a": "Relativer Rechenaufwand (Normiert auf 1k = 1×)",
            "t_a": "A) Kontext-Skalierung: Quadratisch vs. Linear",
            "ann_q": "128k: 16.384×",
            "ann_l": "128k: 128×",
            "formats": ["FP16 / BF16\n(16 Bit)", "INT8\n(8 Bit)", "INT4\n(4 Bit)", "BitNet b1.58\n(≈ 1,585 Bit)"],
            "laptop": "24 GB Laptop /\nSingle-GPU",
            "ylabel_b": "Reiner Gewichtsspeicher (GB, 70 Mrd. Parameter)",
            "t_b": "B) Gewichtsspeicher eines 70B-Modells nach Bitbreite",
        },
        "en": {
            "leg_quad": r"Standard Attention $\mathcal{O}(n^2)$ (bottleneck)",
            "leg_lin": r"Mamba / xLSTM $\mathcal{O}(n)$ (linear)",
            "xlabel_a": "Context length n (tokens)",
            "ylabel_a": "Relative compute (normalized to 1k = 1×)",
            "t_a": "A) Context Scaling: Quadratic vs. Linear",
            "ann_q": "128k: 16,384×",
            "ann_l": "128k: 128×",
            "formats": ["FP16 / BF16\n(16-bit)", "INT8\n(8-bit)", "INT4\n(4-bit)", "BitNet b1.58\n(≈ 1.585-bit)"],
            "laptop": "24 GB laptop /\nsingle GPU",
            "ylabel_b": "Raw weight memory (GB, 70B parameters)",
            "t_b": "B) Weight Memory of a 70B Model by Bit Width",
        },
    }[lang]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left: Exact scaling O(n^2) vs O(n) normalized at n = 1024
    ax = axes[0]
    n_k = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    quad = n_k ** 2
    lin = n_k
    ax.plot(n_k, quad, marker="o", color=RED, lw=2.3, label=L["leg_quad"])
    ax.plot(n_k, lin, marker="s", color=PETROL, lw=2.3, label=L["leg_lin"])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(n_k)
    ax.set_xticklabels([f"{k}k" for k in n_k], fontsize=8.5)
    ax.set_xlabel(L["xlabel_a"], fontsize=9.2, color=DARK)
    ax.set_ylabel(L["ylabel_a"], fontsize=9.0, color=DARK)
    ax.set_title(L["t_a"], fontsize=10.0, fontweight="bold", color=DARK, pad=8)
    ax.annotate(L["ann_q"], xy=(128, 16384), xytext=(32, 8500), arrowprops=dict(arrowstyle="->", color=RED), fontsize=8.5, fontweight="bold", color=RED)
    ax.annotate(L["ann_l"], xy=(128, 128), xytext=(32, 320), arrowprops=dict(arrowstyle="->", color=PETROL), fontsize=8.5, fontweight="bold", color=PETROL)
    ax.grid(True, which="both", linestyle="--", alpha=0.35, color=BORDER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white", edgecolor=BORDER)

    # Right: Exact weight memory for a 70B parameter model across bit widths
    ax = axes[1]
    # Exact memory in GB (decimal 10^9 bytes): 70e9 * bits / 8 / 1e9 = 8.75 * bits
    bits = np.array([16.0, 8.0, 4.0, np.log2(3)])
    mem_gb = 70.0 * bits / 8.0
    colors = [RED, SLATE, CYAN, GREEN]

    bars = ax.bar(L["formats"], mem_gb, color=colors, width=0.56, edgecolor="white", linewidth=1.2, zorder=3)
    for bar, val in zip(bars, mem_gb):
        lbl = fmt_dec(val, 1, lang) + " GB"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 3.2,
            lbl,
            ha="center",
            va="bottom",
            fontsize=9.0,
            fontweight="bold",
            color=DARK,
        )
    ax.axhline(24.0, color=VIOLET, linestyle="--", lw=1.4, zorder=4)
    ax.text(
        3.0,
        29.5,
        L["laptop"],
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=VIOLET,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
    )
    ax.set_ylim(0, 162)
    ax.set_ylabel(L["ylabel_b"], fontsize=9.0, color=DARK)
    ax.set_title(L["t_b"], fontsize=10.0, fontweight="bold", color=DARK, pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4, color=BORDER, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save_all(fig, "anhang-f-05-efficiency-scaling.png", lang)


def render_for_lang(lang: str) -> None:
    make_e1_titanic_eda(lang)
    sync_e2_kohl_test_pyramid(lang)
    make_e2_otel_waterfall(lang)
    make_f01_recursive_depth(lang)
    make_f02_causal_ml(lang)
    make_f03_world_models(lang)
    make_f04_mech_interp_oversight(lang)
    make_f05_efficiency_scaling(lang)
    print(f"[{lang}] Generated/synced all 8 appendix figures.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Appendix E1, E2, and F figures.")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        render_for_lang(lang)


if __name__ == "__main__":
    main()
