#!/usr/bin/env python3
"""
Erzeugt reproduzierbare Konzept- und Datengrafiken für Anhang E2 und Anhang F:
  1. anhang-e2-otel-trace-waterfall.png   (OpenTelemetry-Trace-Waterfall eines Agenten-Laufs)
  2. anhang-f-01-recursive-depth.png      (Standard-Transformer vs. CoT vs. Recursive/Looped)
  3. anhang-f-02-causal-ml-dag.png        (DAG mit Confounder/Collider & Double/Debiased ML)
  4. anhang-f-03-world-models-jepa.png    (Pixel-Vorhersage vs. PMAX/JEPA Latent Prediction -> VLA)
  5. anhang-f-04-mech-interp-oversight.png(Attribution Graphs / SAE & Weak-to-Strong-Lücke)
  6. anhang-f-05-efficiency-scaling.png   (O(n^2) vs. O(n) & 70B-Modell-Speicher bis BitNet b1.58)

Farb-Protokoll gemäß AUTHORING_GUIDE.md:
  - Petrol (#156082), Schieferblau (#3b7ea1), Cyan (#45B0E1), Violett (#6d4c9e), Grün (#2a7b4f)
  - Rot (#c0392b) AUSSCHLIESSLICH für Fehler, Engpässe, Risiken oder Alignment-/Skalierungslücken.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEST_DIRS = [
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


def save_all(fig: plt.Figure, filename: str) -> None:
    for d in DEST_DIRS:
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


def make_e2_otel_waterfall() -> None:
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    spans = [
        ("agent.research (Root-Span)", 0.00, 4.82, PETROL, "4,82 s | 3.180 Tok | OK"),
        ("  1. gen_ai.chat (Planung)", 0.05, 0.84, SLATE, "0,84 s | TTFT 0,21 s | 580->42 Tok"),
        ("  2. gen_ai.execute_tool (search_openalex)", 0.91, 0.62, CYAN, "0,62 s | UNTRUSTED_TEXT"),
        ("  3. gen_ai.chat (Synthese + Wiki-Write)", 1.56, 1.74, SLATE, "1,74 s | 1.420->310 Tok"),
        ("  4. guardrail.citation_audit (Code-Check)", 3.31, 0.04, VIOLET, "0,04 s | 0 Tok | PASS"),
        ("  5. subagent.verifier (isolierter Kontext)", 3.37, 1.41, GREEN, "1,41 s | 520->95 Tok | BELEGT"),
        ("      5a. gen_ai.execute_tool (verify_doi)", 3.72, 0.46, CYAN, "0,46 s | DOI 200 OK"),
    ]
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
    ax.set_yticklabels([s[0] for s in spans], fontsize=9.0, family="monospace", color=DARK)
    ax.set_xlim(0, 7.6)
    ax.set_xticks([0, 1, 2, 3, 4, 5])
    ax.set_xticklabels(["0 s", "1 s", "2 s", "3 s", "4 s", "5 s"], fontsize=9.0)
    ax.set_xlabel("Verstrichene Zeit im Request (OpenTelemetry Trace-Timeline)", fontsize=9.5, color=DARK)
    ax.set_title(
        "OpenTelemetry Trace-Waterfall eines Agenten-Laufs (Beispiel-Struktur für wiki_research_agent)",
        fontsize=11.0,
        fontweight="bold",
        color=DARK,
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.45, color=BORDER, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_items = [
        patches.Patch(color=PETROL, label="Root-Span (Request)"),
        patches.Patch(color=SLATE, label="LLM-Inferenz (gen_ai.chat)"),
        patches.Patch(color=CYAN, label="Tool-Aufruf (execute_tool)"),
        patches.Patch(color=VIOLET, label="Deterministischer Guardrail"),
        patches.Patch(color=GREEN, label="Isolierter Sub-Agent"),
    ]
    ax.legend(handles=legend_items, loc="lower left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=8.0)
    fig.tight_layout()
    save_all(fig, "anhang-e2-otel-trace-waterfall.png")


def make_f01_recursive_depth() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.7))
    titles = [
        "A) Standard-Transformer\n(feste Tiefe L für jedes Token)",
        "B) Explizites Reasoning (CoT / RLVR)\n(Denken über lange Token-Ketten)",
        "C) Recursive / Looped Transformer\n(variable Tiefe im Vektorraum)",
    ]
    for ax, title in zip(axes, titles):
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.set_title(title, fontsize=9.8, fontweight="bold", color=DARK, pad=8)

    # Panel A: Standard fixed depth
    ax = axes[0]
    draw_box(ax, 1.5, 0.6, 7.0, 1.0, "Eingabe-Token (egal ob leicht/schwer)", fc="#f1f5f9", ec=SLATE, fontsize=8.3)
    for i, y in enumerate([2.3, 3.8, 5.3, 6.8], 1):
        draw_box(ax, 2.0, y, 6.0, 0.95, f"Block {i} (eigene Gewichte $W_{i}$)", fc="#e6f2f7", ec=PETROL, fontsize=8.4)
        draw_arrow(ax, (5.0, y - 0.55 if i > 1 else 1.65), (5.0, y - 0.05), color=PETROL)
    draw_box(ax, 2.0, 8.4, 6.0, 0.95, "Nächstes Token (Ausgabe)", fc="#dcfce7", ec=GREEN, fontsize=8.5, bold=True)
    draw_arrow(ax, (5.0, 7.8), (5.0, 8.35), color=GREEN)
    ax.text(5.0, 0.05, "Nachteil: „und“ kostet gleich viel wie ein Beweis", ha="center", fontsize=8.0, color=RED, style="italic")

    # Panel B: Explicit CoT
    ax = axes[1]
    draw_box(ax, 1.0, 7.6, 8.0, 1.1, "Frage / schweres Problem", fc="#f1f5f9", ec=SLATE, fontsize=8.5)
    for idx, (x, lbl) in enumerate([(0.6, "Tok 1"), (3.0, "Tok 2"), (5.4, "Tok 3"), (7.8, "...") ]):
        draw_box(ax, x, 4.7, 1.9, 1.1, lbl, fc="#e6f2f7", ec=CYAN, fontsize=8.2)
    draw_arrow(ax, (5.0, 7.55), (1.55, 5.85), color=SLATE)
    draw_arrow(ax, (2.55, 5.25), (2.95, 5.25), color=PETROL)
    draw_arrow(ax, (4.95, 5.25), (5.35, 5.25), color=PETROL)
    draw_arrow(ax, (7.35, 5.25), (7.75, 5.25), color=PETROL)
    draw_box(ax, 1.2, 2.6, 7.6, 1.2, "Diskreter Text-Engpaß:\njeder Gedanke -> 1 Token -> neuer Pass", fc="#fef2f2", ec=RED, tc=RED, fontsize=8.2)
    draw_arrow(ax, (5.0, 4.65), (5.0, 3.85), color=RED)
    draw_box(ax, 1.8, 0.8, 6.4, 1.0, "Antwort (gut lesbar, aber teuer)", fc="#dcfce7", ec=GREEN, fontsize=8.4, bold=True)
    draw_arrow(ax, (5.0, 2.55), (5.0, 1.85), color=GREEN)

    # Panel C: Looped / Recurrent Depth
    ax = axes[2]
    draw_box(ax, 1.5, 0.8, 7.0, 1.0, "Eingabe-Embedding (Startzustand $h_0$)", fc="#f1f5f9", ec=SLATE, fontsize=8.3)
    draw_box(ax, 1.6, 3.8, 5.4, 2.2, "Geteilter Kernblock\n(feste Parameter $W$)\n\nLatenter Zustand $h_r$", fc="#ede9fe", ec=VIOLET, tc=DARK, fontsize=8.6, bold=True, lw=1.8)
    draw_arrow(ax, (4.3, 1.85), (4.3, 3.75), color=PETROL)
    # Loop arrow on right
    draw_arrow(ax, (7.05, 5.55), (7.05, 4.25), color=VIOLET, lw=2.0, rad=-0.95)
    ax.text(8.55, 4.9, "r Schleifen\n(z. B. r=2\noder r=32)", ha="center", va="center", fontsize=8.1, color=VIOLET, fontweight="bold")
    draw_box(ax, 1.6, 7.8, 5.4, 1.1, "Nächstes Token (Ausgabe)", fc="#dcfce7", ec=GREEN, fontsize=8.5, bold=True)
    draw_arrow(ax, (4.3, 6.05), (4.3, 7.75), color=GREEN)
    ax.text(5.0, 0.05, "Trade-off: kompakt & tief, aber schwer prüfbar", ha="center", fontsize=8.0, color=MUTED, style="italic")

    fig.tight_layout()
    save_all(fig, "anhang-f-01-recursive-depth.png")


def make_f02_causal_ml() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    for ax in axes:
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

    # Left: DAG with Confounder & Collider
    ax = axes[0]
    ax.set_title("A) Kausaler Graph (DAG): Warum Korrelation täuscht", fontsize=10.2, fontweight="bold", color=DARK, pad=8)
    draw_box(ax, 3.1, 7.3, 3.8, 1.4, "Confounder Z\n(z. B. Fallschwere /\nKaufbereitschaft)", fc="#fef2f2", ec=RED, tc=RED, fontsize=8.5, bold=True)
    draw_box(ax, 0.4, 3.8, 3.3, 1.5, "Behandlung T\n(z. B. Therapie\noder Rabatt)", fc="#e6f2f7", ec=PETROL, fontsize=8.6, bold=True)
    draw_box(ax, 6.3, 3.8, 3.3, 1.5, "Ergebnis Y\n(z. B. Heilung\noder Umsatz)", fc="#dcfce7", ec=GREEN, fontsize=8.6, bold=True)
    draw_box(ax, 3.1, 0.7, 3.8, 1.3, "Collider C\n(NICHT konditionieren!)", fc="#fff7ed", ec=RED, tc=RED, fontsize=8.2, ls="--")

    draw_arrow(ax, (4.2, 7.25), (2.2, 5.38), color=RED, lw=1.8, ls="--")
    draw_arrow(ax, (5.8, 7.25), (7.8, 5.38), color=RED, lw=1.8, ls="--")
    draw_arrow(ax, (3.75, 4.55), (6.25, 4.55), color=PETROL, lw=2.3)
    ax.text(5.0, 5.12, "Kausaler\nEffekt", ha="center", va="center", fontsize=8.2, fontweight="bold", color=PETROL)
    ax.text(5.0, 4.10, r"$P(Y \mid do(T))$", ha="center", fontsize=8.2, color=PETROL)

    draw_arrow(ax, (2.2, 3.75), (4.2, 2.05), color=MUTED, lw=1.3)
    draw_arrow(ax, (7.8, 3.75), (5.8, 2.05), color=MUTED, lw=1.3)
    ax.text(5.0, 9.25, "Scheinkorrelation über Z verzerrt naive ML-Vorhersagen", ha="center", fontsize=8.2, color=RED, style="italic")

    # Right: Double / Debiased ML (DML)
    ax = axes[1]
    ax.set_title("B) Double / Debiased ML (Chernozhukov et al., 2018)", fontsize=10.2, fontweight="bold", color=DARK, pad=8)
    draw_box(ax, 3.2, 8.0, 3.6, 1.2, "Störfaktoren Z\n(hohe Dimension)", fc="#f1f5f9", ec=SLATE, fontsize=8.5, bold=True)
    draw_box(ax, 0.5, 5.2, 4.0, 1.4, "ML-Modell 1 (Cross-Fit)\nschätzt Behandlung T̂(Z)", fc="#e6f2f7", ec=PETROL, fontsize=8.3)
    draw_box(ax, 5.5, 5.2, 4.0, 1.4, "ML-Modell 2 (Cross-Fit)\nschätzt Ergebnis Ŷ(Z)", fc="#e6f2f7", ec=PETROL, fontsize=8.3)
    draw_box(ax, 0.5, 2.7, 4.0, 1.3, "Residuum T̃ = T - T̂(Z)\n(Z herausgerechnet)", fc="#ede9fe", ec=VIOLET, fontsize=8.3)
    draw_box(ax, 5.5, 2.7, 4.0, 1.3, "Residuum Ỹ = Y - Ŷ(Z)\n(Z herausgerechnet)", fc="#ede9fe", ec=VIOLET, fontsize=8.3)
    draw_box(ax, 1.8, 0.5, 6.4, 1.2, "Regression von Ỹ auf T̃  -->  unverzerrter Effekt θ̂", fc="#dcfce7", ec=GREEN, fontsize=8.6, bold=True)

    draw_arrow(ax, (4.3, 7.95), (2.6, 6.65), color=SLATE)
    draw_arrow(ax, (5.7, 7.95), (7.4, 6.65), color=SLATE)
    draw_arrow(ax, (2.5, 5.15), (2.5, 4.05), color=VIOLET)
    draw_arrow(ax, (7.5, 5.15), (7.5, 4.05), color=VIOLET)
    draw_arrow(ax, (3.2, 2.65), (4.4, 1.75), color=GREEN, lw=1.8)
    draw_arrow(ax, (6.8, 2.65), (5.6, 1.75), color=GREEN, lw=1.8)

    fig.tight_layout()
    save_all(fig, "anhang-f-02-causal-ml-dag.png")


def make_f03_world_models() -> None:
    fig, ax = plt.subplots(figsize=(11.8, 5.0))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    ax.set_title(
        "World Models: Pixel-Rekonstruktion vs. Latente Vorhersage (PMAX 1993 -> JEPA / V-JEPA 2 -> VLA)",
        fontsize=10.8,
        fontweight="bold",
        color=DARK,
        pad=10,
    )

    # Top lane: Generative Pixel Prediction (Bottleneck)
    ax.text(0.2, 7.45, "1) Generatives Pixel-Modell (Video-Rekonstruktion)", fontsize=9.3, fontweight="bold", color=RED)
    draw_box(ax, 0.2, 5.7, 2.3, 1.3, "Video-Kontext\n$x_t$ (Pixel)", fc="#f1f5f9", ec=SLATE, fontsize=8.5)
    draw_box(ax, 3.2, 5.7, 2.7, 1.3, "Encoder + Prädiktor", fc="#e6f2f7", ec=SLATE, fontsize=8.5)
    draw_box(ax, 6.6, 5.7, 2.6, 1.3, "Pixel-Decoder", fc="#fef2f2", ec=RED, tc=RED, fontsize=8.5)
    draw_box(ax, 9.9, 5.7, 3.8, 1.3, r"Alle künftigen Pixel $\hat{x}_{t+1}$" + "\n(Blätter, Schatten, Rauschen!)", fc="#fef2f2", ec=RED, tc=RED, fontsize=8.3, bold=True)
    draw_arrow(ax, (2.55, 6.35), (3.15, 6.35), color=SLATE)
    draw_arrow(ax, (5.95, 6.35), (6.55, 6.35), color=RED)
    draw_arrow(ax, (9.25, 6.35), (9.85, 6.35), color=RED)

    # Divider
    ax.plot([0.2, 13.7], [5.05, 5.05], color=BORDER, linestyle="--", linewidth=1.0)

    # Bottom lane: PMAX / JEPA Latent Space -> Planning / VLA
    ax.text(0.2, 4.45, "2) Vorhersage im abstrakten Repräsentationsraum (Schmidhuber & Prelinger PMAX 1993 -> JEPA / V-JEPA 2)", fontsize=9.3, fontweight="bold", color=PETROL)
    draw_box(ax, 0.2, 2.6, 2.1, 1.2, "Kontext $x_t$\n(Kamera/Video)", fc="#f1f5f9", ec=PETROL, fontsize=8.3)
    draw_box(ax, 2.9, 2.6, 2.1, 1.2, "Encoder $E_x$\n" + r"$\rightarrow s_t$", fc="#e6f2f7", ec=PETROL, fontsize=8.5, bold=True)
    draw_box(ax, 5.7, 2.6, 2.4, 1.2, "Latent-Prädiktor\n" + r"$P(s_t, a_t) \rightarrow \hat{s}_{t+\Delta}$", fc="#ede9fe", ec=VIOLET, fontsize=8.3, bold=True)
    draw_box(ax, 5.7, 0.5, 2.4, 1.1, "Aktion $a_t$ / Ziel\n(Planung im Kopf)", fc="#e0f2fe", ec=CYAN, fontsize=8.2)
    draw_box(ax, 8.9, 2.6, 2.3, 1.2, "Vergleich im\nLatent Space\n" + r"$\|\hat{s} - s_{t+\Delta}\|$", fc="#dcfce7", ec=GREEN, fontsize=8.2, bold=True)
    draw_box(ax, 8.9, 0.5, 2.3, 1.1, "Ziel-Encoder $E_y$\n" + r"(aus $x_{t+\Delta}$)", fc="#f1f5f9", ec=SLATE, fontsize=8.2)
    draw_box(ax, 11.8, 2.1, 2.0, 2.0, "Roboter-Policy\n/ VLA (π₀)\nFlow Matching\n-> Motoren", fc="#e6f2f7", ec=PETROL, fontsize=8.3, bold=True)

    draw_arrow(ax, (2.35, 3.2), (2.85, 3.2), color=PETROL)
    draw_arrow(ax, (5.05, 3.2), (5.65, 3.2), color=PETROL)
    draw_arrow(ax, (6.9, 1.65), (6.9, 2.55), color=CYAN)
    draw_arrow(ax, (8.15, 3.2), (8.85, 3.2), color=GREEN, lw=1.8)
    draw_arrow(ax, (10.05, 1.65), (10.05, 2.55), color=SLATE)
    draw_arrow(ax, (11.25, 3.15), (11.75, 3.15), color=PETROL, lw=1.8)
    ax.text(10.05, 0.12, "Anti-Kollaps-Regel verhindert triviale Konstant-Lösung", ha="center", fontsize=7.9, color=VIOLET, style="italic")

    fig.tight_layout()
    save_all(fig, "anhang-f-03-world-models-jepa.png")


def make_f04_mech_interp_oversight() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left: Attribution Graph / SAE concept
    ax = axes[0]
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("A) Mechanistische Interpretierbarkeit (SAE & Attribution Graphs)", fontsize=9.8, fontweight="bold", color=DARK, pad=8)
    draw_box(ax, 0.4, 7.6, 9.2, 1.3, "Prompt: „Die Hauptstadt des Bundesstaats mit Dallas ist ...“", fc="#f1f5f9", ec=SLATE, fontsize=8.5, bold=True)
    draw_box(ax, 0.4, 5.1, 3.6, 1.4, "Rohe Neuronen\n(polysemantisch:\nviele Konzepte gemischt)", fc="#fef2f2", ec=RED, tc=RED, fontsize=8.1)
    draw_box(ax, 5.2, 5.1, 4.4, 1.4, "Sparse Autoencoder / Transcoder\nzerlegt in interpretierbare\nEinzelmerkmale (Features)", fc="#ede9fe", ec=VIOLET, fontsize=8.2, bold=True)
    draw_arrow(ax, (4.05, 5.8), (5.15, 5.8), color=VIOLET, lw=1.8)
    draw_arrow(ax, (2.2, 7.55), (2.2, 6.55), color=SLATE)

    draw_box(ax, 0.5, 2.3, 2.5, 1.2, "Feature:\n„Stadt Dallas“", fc="#e6f2f7", ec=PETROL, fontsize=8.3)
    draw_box(ax, 3.75, 2.3, 2.5, 1.2, "Zwischen-Feature:\n„Bundesstaat Texas“", fc="#e6f2f7", ec=CYAN, fontsize=8.3, bold=True)
    draw_box(ax, 7.0, 2.3, 2.5, 1.2, "Ausgabe-Logit:\n„Austin“", fc="#dcfce7", ec=GREEN, fontsize=8.4, bold=True)
    draw_arrow(ax, (7.4, 5.05), (5.0, 3.55), color=VIOLET)
    draw_arrow(ax, (3.05, 2.9), (3.7, 2.9), color=PETROL, lw=1.8)
    draw_arrow(ax, (6.3, 2.9), (6.95, 2.9), color=GREEN, lw=1.8)
    ax.text(5.0, 0.7, "Schaltkreis-Nachweis (Lindsey et al., 2025):\nGezieltes Eingreifen auf „Texas“ ändert die Ausgabe vorhersagbar.", ha="center", fontsize=8.0, color=MUTED, style="italic")

    # Right: Weak-to-Strong schematic curve (explicitly labeled as illustration)
    ax = axes[1]
    x = np.array([1, 2, 3, 4])
    labels = ["Klein\n(Lehrer)", "Mittel", "Groß", "Sehr groß\n(Schüler)"]
    ceiling = np.array([0.55, 0.70, 0.84, 0.94])
    naive = np.array([0.55, 0.63, 0.69, 0.73])
    improved = np.array([0.55, 0.67, 0.78, 0.86])

    ax.plot(x, ceiling, marker="o", color=GREEN, lw=2.2, label="Obergrenze (voll überwacht / Gold-Labels)")
    ax.plot(x, improved, marker="s", color=PETROL, lw=2.2, label="Stark + Zuversichts-Verlust / Verifier")
    ax.plot(x, naive, marker="^", color=SLATE, lw=2.0, linestyle="--", label="Stark nur mit schwachen Lehrer-Labels")
    ax.axhline(0.55, color=MUTED, linestyle=":", lw=1.2, label="Leistung des schwachen Aufsehers")

    # Highlight remaining alignment gap in red (strict Red Protocol!)
    ax.annotate(
        "",
        xy=(4.12, 0.935),
        xytext=(4.12, 0.735),
        arrowprops=dict(arrowstyle="<->", color=RED, lw=2.0),
    )
    ax.text(4.20, 0.835, "Verbleibende\nAufsichts-\nLücke", ha="left", va="center", fontsize=8.0, color=RED, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_xlim(0.8, 4.92)
    ax.set_ylim(0.45, 1.02)
    ax.set_ylabel("Aufgabengüte (schematisch, zur Illustration)", fontsize=9.0, color=DARK)
    ax.set_title("B) Scalable Oversight: Weak-to-Strong (nach Burns et al., 2023)", fontsize=9.8, fontweight="bold", color=DARK, pad=8)
    ax.grid(True, linestyle="--", alpha=0.4, color=BORDER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white", edgecolor=BORDER)

    fig.tight_layout()
    save_all(fig, "anhang-f-04-mech-interp-oversight.png")


def make_f05_efficiency_scaling() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Left: Exact scaling O(n^2) vs O(n) normalized at n = 1024
    ax = axes[0]
    n_k = np.array([1, 2, 4, 8, 16, 32, 64, 128])
    quad = n_k ** 2
    lin = n_k
    ax.plot(n_k, quad, marker="o", color=RED, lw=2.3, label=r"Standard-Attention $\mathcal{O}(n^2)$ (Engpaß)")
    ax.plot(n_k, lin, marker="s", color=PETROL, lw=2.3, label=r"Mamba / xLSTM $\mathcal{O}(n)$ (linear)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(n_k)
    ax.set_xticklabels([f"{k}k" for k in n_k], fontsize=8.5)
    ax.set_xlabel("Kontextlänge n (Tokens)", fontsize=9.2, color=DARK)
    ax.set_ylabel("Relativer Rechenaufwand (Normiert auf 1k = 1×)", fontsize=9.0, color=DARK)
    ax.set_title("A) Kontext-Skalierung: Quadratisch vs. Linear", fontsize=10.0, fontweight="bold", color=DARK, pad=8)
    ax.annotate("128k: 16.384×", xy=(128, 16384), xytext=(32, 8500), arrowprops=dict(arrowstyle="->", color=RED), fontsize=8.5, fontweight="bold", color=RED)
    ax.annotate("128k: 128×", xy=(128, 128), xytext=(32, 320), arrowprops=dict(arrowstyle="->", color=PETROL), fontsize=8.5, fontweight="bold", color=PETROL)
    ax.grid(True, which="both", linestyle="--", alpha=0.35, color=BORDER)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white", edgecolor=BORDER)

    # Right: Exact weight memory for a 70B parameter model across bit widths
    ax = axes[1]
    formats = ["FP16 / BF16\n(16 Bit)", "INT8\n(8 Bit)", "INT4\n(4 Bit)", "BitNet b1.58\n(1,58 Bit)"]
    # Exact memory in GB (decimal 10^9 bytes): 70e9 * bits / 8 / 1e9 = 8.75 * bits
    bits = np.array([16.0, 8.0, 4.0, np.log2(3)])
    mem_gb = 70.0 * bits / 8.0
    colors = [RED, SLATE, CYAN, GREEN]

    bars = ax.bar(formats, mem_gb, color=colors, width=0.56, edgecolor="white", linewidth=1.2, zorder=3)
    for bar, val in zip(bars, mem_gb):
        lbl = f"{val:.1f}".replace(".", ",") + " GB"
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
        "24 GB Laptop /\nSingle-GPU",
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=VIOLET,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85),
    )
    ax.set_ylim(0, 162)
    ax.set_ylabel("Reiner Gewichtsspeicher (GB, 70 Mrd. Parameter)", fontsize=9.0, color=DARK)
    ax.set_title("B) Gewichtsspeicher eines 70B-Modells nach Bitbreite", fontsize=10.0, fontweight="bold", color=DARK, pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.4, color=BORDER, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save_all(fig, "anhang-f-05-efficiency-scaling.png")


if __name__ == "__main__":
    make_e2_otel_waterfall()
    make_f01_recursive_depth()
    make_f02_causal_ml()
    make_f03_world_models()
    make_f04_mech_interp_oversight()
    make_f05_efficiency_scaling()
    print("Alle 6 Grafiken erfolgreich erzeugt und synchronisiert.")
