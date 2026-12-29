#!/usr/bin/env python3
"""
Erzeugt alle Matplotlib-Grafiken und optimierten Bild-Vergleiche fuer Vorlesung 11
(100 % reproduzierbar aus gecachten JSONs und vl11_raw_crops/, ohne Quellenangaben
direkt im Bild; unterstuetzt --lang de|en|all) und synchronisiert sie in:
  - assets/figures/ (bzw. assets/figures/en/)
  - web/public/figures/ (bzw. web/public/figures/en/)
  - slides/public/figures/ (bzw. slides/public/figures/en/)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.ticker import FuncFormatter
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT / "assets" / "figures" / "src"
RAW_CROPS = SRC_DIR / "vl11_raw_crops"
IMG_CORDOBA = ROOT / "assets" / "figures" / "11-blueprint-puente-romano-cordoba.jpg"

BASE_DEST_DIRS = [
    ROOT / "assets" / "figures",
    ROOT / "web" / "public" / "figures",
    ROOT / "slides" / "public" / "figures",
]

# Kurs-Farbpalette (kein Rot fuer neutrale Kurven; Rot nur fuer Fehler/Halluzinationen!)
PETROL = "#0f5c6e"
TEAL = "#1a7a6d"
AMBER = "#b8732a"
SLATE = "#475569"
LIGHT_SLATE = "#cbd5e1"
RED = "#b91c1c"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})


def fmt_num(decimals: int = 1, lang: str = "de"):
    def _f(val, _pos):
        s = f"{val:.{decimals}f}".replace("-", "−")
        if lang == "de":
            s = s.replace(".", ",")
        return s
    return FuncFormatter(_f)


def fmt_val(val: float, decimals: int, lang: str, signed: bool = False) -> str:
    spec = f"{val:+.{decimals}f}" if signed else f"{val:.{decimals}f}"
    spec = spec.replace("-", "−")
    return spec.replace(".", ",") if lang == "de" else spec


def save_fig(fig: plt.Figure, name: str, lang: str, dpi: int = 180) -> None:
    dest_first = None
    for base in BASE_DEST_DIRS:
        d = base / "en" if lang == "en" else base
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / name, dpi=dpi, bbox_inches="tight", facecolor="#ffffff")
        if dest_first is None:
            dest_first = d / name
    plt.close(fig)
    sz = dest_first.stat().st_size / 1024
    prefix = "en/" if lang == "en" else ""
    print(f"  [FIG:{lang}] {prefix}{name} ({sz:.1f} KB)")


def save_pil_jpg(img: Image.Image, name: str, lang: str, quality: int = 88) -> None:
    dest_first = None
    for base in BASE_DEST_DIRS:
        d = base / "en" if lang == "en" else base
        d.mkdir(parents=True, exist_ok=True)
        img.save(d / name, format="JPEG", quality=quality, optimize=True)
        if dest_first is None:
            dest_first = d / name
    sz = dest_first.stat().st_size / 1024
    prefix = "en/" if lang == "en" else ""
    print(f"  [JPG:{lang}] {prefix}{name} ({sz:.1f} KB)")


def fig1_halluzination_paradoxon(lang: str) -> None:
    """
    2-Panel-Grafik:
    Links: Multiple-Choice-Pruefungs-Paradoxon (warum Raten selbst bei T=0 optimal ist)
    Rechts: Reale gemessene Next-Token-Wahrscheinlichkeiten von Qwen3-0.6B ohne vs. mit <quelle>
    """
    en = lang == "en"
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), gridspec_kw={"width_ratios": [1.05, 1.0]})

    labels = (
        ['Honest abstention\n("I don\'t know")', "Confident guessing\n(25% random chance)"]
        if en else
        ["Ehrlich passen\n(„Weiß ich nicht“)", "Selbstbewußt raten\n(25 % Zufallstreffer)"]
    )
    x = np.arange(len(labels))
    w = 0.34
    std_eval = [0.0, 0.25]
    cal_eval = [0.0, 0.25 * 1.0 + 0.75 * (-1.0)]

    b1 = ax1.bar(
        x - w / 2, std_eval, w,
        label="Standard benchmark (Right +1, Wrong 0)" if en else "Standard-Benchmark (Richtig +1, Falsch 0)",
        color=AMBER, edgecolor="#ffffff",
    )
    b2 = ax1.bar(
        x + w / 2, cal_eval, w,
        label="Calibrated scoring (Right +1, Wrong −1)" if en else "Kalibrierte Bewertung (Richtig +1, Falsch −1)",
        color=TEAL, edgecolor="#ffffff",
    )
    ax1.axhline(0, color=SLATE, linewidth=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Expected score per question" if en else "Erwartete Punktzahl pro Frage", fontsize=10)
    ax1.set_ylim(-0.76, 0.48)
    ax1.yaxis.set_major_formatter(fmt_num(1, lang))
    ax1.set_title(
        "A · The Multiple-Choice Exam Paradox" if en else "A · Das Multiple-Choice-Prüfungs-Paradoxon",
        fontsize=11.5, fontweight="bold", color=PETROL, pad=10,
    )
    ax1.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="#f8fafc")

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            dy = 0.025 if val >= 0 else -0.03
            txt = fmt_val(val, 2, lang, signed=True)
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + dy,
                txt,
                ha="center",
                va=va,
                fontsize=9.5,
                fontweight="bold",
                color=RED if val < 0 else "#0f172a",
            )

    ax1.annotate(
        "Without penalties,\nguessing always wins!" if en else "Ohne Strafpunkte ist\nRaten immer besser!",
        xy=(1 - w / 2 - 0.04, 0.23),
        xytext=(-0.08, 0.31),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.5),
        fontsize=8.9,
        fontweight="bold",
        color=AMBER,
    )

    hp = json.loads((SRC_DIR / "vl11_hallucination_probs.json").read_text(encoding="utf-8"))
    b_map = {d["token"]: d["prob"] for d in hp["blank_top8"]}
    g_map = {d["token"]: d["prob"] for d in hp["grounded_top8"]}
    cands = (
        [
            '"1" (→ Art. 10, wrong!)',
            '"2" (fabricated)',
            '"3" (fabricated)',
            '"4" (→ Art. 4a, correct!)',
        ]
        if en else
        [
            "„1“ (→ Art. 10, falsch!)",
            "„2“ (erfunden)",
            "„3“ (erfunden)",
            "„4“ (→ Art. 4a, korrekt!)",
        ]
    )
    keys = ["1", "2", "3", "4"]
    p_blank = [b_map.get(k, 0.0) for k in keys]
    p_grounded = [g_map.get(k, 0.0) for k in keys]
    y = np.arange(len(cands))
    h = 0.35

    ax2.barh(
        y + h / 2, [p * 100 for p in p_blank], h,
        label="Bare Qwen3-0.6B (no <source>)" if en else "Blankes Qwen3-0.6B (ohne <quelle>)",
        color=RED, alpha=0.84,
    )
    ax2.barh(
        y - h / 2, [p * 100 for p in p_grounded], h,
        label="Qwen3-0.6B with <source> (Grounding)" if en else "Qwen3-0.6B mit <quelle> (Grounding)",
        color=TEAL,
    )
    ax2.set_yticks(y)
    ax2.set_yticklabels(cands, fontsize=9.4)
    ax2.set_xlabel("Measured next-token probability (%)" if en else "Gemessene Next-Token-Wahrscheinlichkeit (%)", fontsize=9.8)
    ax2.set_xlim(0, 114)
    ax2.set_title(
        'B · Real Qwen3-0.6B Run: "The new article is Article ___"' if en
        else "B · Reale Qwen3-0.6B-Messung: „Der neue Artikel ist Artikel ___“",
        fontsize=10.6 if en else 10.8, fontweight="bold", color=PETROL, pad=10,
    )
    ax2.legend(loc="center right", fontsize=8.3, frameon=True, facecolor="#f8fafc")
    ax2.invert_yaxis()

    for i, (pb, pg) in enumerate(zip(p_blank, p_grounded)):
        pct_b = f"{pb*100:.1f}%" if en else f"{pb*100:.1f} %".replace(".", ",")
        pct_g = f"{pg*100:.1f}%" if en else f"{pg*100:.1f} %".replace(".", ",")
        ax2.text(pb * 100 + 1.5, i + h / 2, pct_b, va="center", fontsize=8.8, color=RED, fontweight="bold")
        ax2.text(pg * 100 + 1.5, i - h / 2, pct_g, va="center", fontsize=8.8, color=TEAL, fontweight="bold")

    fig.tight_layout(pad=1.6)
    save_fig(fig, "11-halluzination-singleton-paradoxon.png", lang)


def fig2_grounding_vergleich(lang: str) -> None:
    """Reale 4-Wege-Grounding-Messung auf Qwen3-0.6B (T=0) + Retrieval-Trefferquoten."""
    en = lang == "en"
    data = json.loads((SRC_DIR / "vl11_grounding_data.json").read_text(encoding="utf-8"))
    qs = data["questions"]
    n_total = len(qs)

    methods = (
        [
            ("Bare LLM\n(T = 0)", "blank"),
            ("Boundaries\nprompt", "boundaries"),
            ("Markdown\n(no chunking)", "markdown_no_chunk"),
            ("Hybrid RAG\n(450-char chunks)", "hybrid_rag"),
        ]
        if en else
        [
            ("Blankes LLM\n(T = 0)", "blank"),
            ("Boundaries-\nPrompt", "boundaries"),
            ("Markdown\n(ohne Chunking)", "markdown_no_chunk"),
            ("Hybrid-RAG\n(450 Z. Chunks)", "hybrid_rag"),
        ]
    )
    korrekt, verweigert, unvollst, halluz = [], [], [], []
    for _, key in methods:
        k = v = u = h = 0
        for q in qs:
            ans = q["answers"][key]
            if ans["correct"]:
                k += 1
            elif ans["status"] == "verweigert":
                v += 1
            elif ans["status"] == "unvollstaendig":
                u += 1
            else:
                h += 1
        korrekt.append(k)
        verweigert.append(v)
        unvollst.append(u)
        halluz.append(h)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.48})
    ax1.grid(False)
    ax2.grid(False)

    x = np.arange(len(methods))
    b_unv = [a + b for a, b in zip(korrekt, verweigert)]
    b_hal = [a + b + c for a, b, c in zip(korrekt, verweigert, unvollst)]
    ax1.bar(
        x, korrekt, 0.54,
        label="Correct (right fact or proper abstention)" if en else "Korrekt (Fakt oder korrekte Verweigerung)",
        color=TEAL,
    )
    ax1.bar(
        x, verweigert, 0.54, bottom=korrekt,
        label="Cautious abstention (no fabrication harm)" if en else "Vorsichtig verweigert (kein Schaden)",
        color=AMBER,
    )
    if sum(unvollst) > 0:
        ax1.bar(
            x, unvollst, 0.54, bottom=b_unv,
            label="Incomplete (partial figure missing)" if en else "Unvollständig (Teilzahl fehlt)",
            color=SLATE,
        )
    ax1.bar(
        x, halluz, 0.54, bottom=b_hal,
        label="Hallucinated / wrongly guessed" if en else "Halluziniert / falsch geraten",
        color=RED,
    )

    for i in range(len(methods)):
        if korrekt[i] > 0:
            ax1.text(i, korrekt[i] / 2, f"{korrekt[i]}/{n_total}", ha="center", va="center", color="#fff", fontweight="bold", fontsize=10)
        if verweigert[i] > 0:
            ax1.text(i, korrekt[i] + verweigert[i] / 2, f"{verweigert[i]}", ha="center", va="center", color="#fff", fontweight="bold", fontsize=9.5)
        if unvollst[i] > 0:
            ax1.text(i, b_unv[i] + unvollst[i] / 2, f"{unvollst[i]}", ha="center", va="center", color="#fff", fontweight="bold", fontsize=9.5)
        if halluz[i] > 0:
            lbl = f"{halluz[i]}/{n_total}" if halluz[i] == n_total else f"{halluz[i]}"
            ax1.text(i, b_hal[i] + halluz[i] / 2, lbl, ha="center", va="center", color="#fff", fontweight="bold", fontsize=10)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in methods], fontsize=8.9, fontweight="bold")
    ax1.set_ylabel("Number of course questions (out of 6)" if en else "Anzahl Kursfragen (von 6)", fontsize=10)
    ax1.set_ylim(0, 7.8)
    ax1.set_yticks(range(0, 7))
    ax1.set_title(
        "A · Qwen3-0.6B (T = 0): 4-Stage Comparison on Lectures 01–10" if en
        else "A · Qwen3-0.6B (T = 0): 4-Stufen-Vergleich auf VL 01–10",
        fontsize=10.7 if en else 11.0, fontweight="bold", color=PETROL, pad=10,
    )
    ax1.legend(loc="upper center", fontsize=8.0, frameon=True, facecolor="#f8fafc", ncol=1)

    rs = data["retrieval_summary"]
    ret_labels = (
        [
            "Markdown index+grep\n(Top-1, no chunking)",
            "BM25 (200 chars) Top-3",
            "BM25 (450 chars) Top-3",
            "Dense e5-small (450 chars)",
            "Hybrid RRF (450 chars)",
        ]
        if en else
        [
            "Markdown index+grep\n(Top-1, kein Chunking)",
            "BM25 (200 Z.) Top-3",
            "BM25 (450 Z.) Top-3",
            "Dense e5-small (450 Z.)",
            "Hybrid RRF (450 Z.)",
        ]
    )
    ret_vals = [
        rs["md_no_chunk_top1"],
        rs["bm25_200_top3"],
        rs["bm25_450_top3"],
        rs["dense_450_top3"],
        rs["hybrid_450_top3"],
    ]
    ret_cols = [TEAL, AMBER, SLATE, PETROL, TEAL]
    y = np.arange(len(ret_labels))
    bars = ax2.barh(y, ret_vals, height=0.54, color=ret_cols)
    ax2.set_yticks(y)
    ax2.set_yticklabels(ret_labels, fontsize=8.9)
    ax2.set_xlim(0, 5.6)
    ax2.set_xticks(range(0, 6))
    ax2.set_xlabel(
        "Target facts retrieved (out of 5 answerable questions)" if en
        else "Gefundene Ziel-Fakten (von 5 beantwortbaren Fragen)",
        fontsize=9.5,
    )
    ax2.set_title(
        "B · Retrieval Hit Rate by Method & Chunking" if en
        else "B · Retrieval-Trefferquote nach Methode & Chunking",
        fontsize=11.0, fontweight="bold", color=PETROL, pad=10,
    )
    ax2.invert_yaxis()
    for bar, v in zip(bars, ret_vals):
        pct = f"{v}/5 ({v*20}%)" if en else f"{v}/5 ({v*20} %)"
        ax2.text(v + 0.12, bar.get_y() + bar.get_height() / 2, pct, va="center", fontsize=9.3, fontweight="bold", color="#0f172a")

    fig.subplots_adjust(left=0.06, right=0.98, top=0.89, bottom=0.15, wspace=0.52)
    save_fig(fig, "11-grounding-4wege-vergleich.png", lang)


def fig3_diffusion_2d(lang: str) -> None:
    """2x2-Raster-Grafik aus unserem echten PyTorch-2D-DDPM-Training & CFG-Sampling (optimal fuer 16:9 & Webbook)."""
    en = lang == "en"
    data = json.loads((SRC_DIR / "vl11_diffusion_data.json").read_text(encoding="utf-8"))
    tp = np.array(data["true_points"]["coords"])
    tl = np.array(data["true_points"]["labels"])

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 6.4))

    # Panel A: Real MSE Training Loss
    ax = axes[0, 0]
    ep = [d["epoch"] for d in data["loss_history"]]
    ls = [d["mse_loss"] for d in data["loss_history"]]
    ax.plot(ep, ls, color=PETROL, lw=2.5)
    for snap_ep in [1, 30, 150, 600]:
        lv = data["epoch_snapshots"][str(snap_ep)]["mse_loss"]
        ax.scatter([snap_ep], [lv], color=AMBER, s=54, zorder=5)
    ax.set_title(
        "A · Training: MSE Noise Loss (600 Epochs)" if en else "A · Training: MSE-Rauschverlust (600 Epochen)",
        fontsize=11.5, fontweight="bold", color=PETROL, pad=7,
    )
    ax.set_xlabel("Epoch" if en else "Epoche", fontsize=10)
    ax.set_ylabel("||ε − ε̂||²", fontsize=10)
    ax.set_ylim(0.25, 1.02)
    ax.yaxis.set_major_formatter(fmt_num(1, lang))
    ax.annotate(
        "Start: 0.948" if en else "Start: 0,948",
        xy=(1, 0.948), xytext=(70, 0.90),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.3),
        fontsize=9.0, fontweight="bold", color=AMBER,
    )
    ax.annotate(
        "Ep. 600: 0.322 (Min. 0.307)" if en else "Ep. 600: 0,322 (Min. 0,307)",
        xy=(600, 0.322), xytext=(265, 0.50),
        arrowprops=dict(arrowstyle="->", color=PETROL, lw=1.3),
        fontsize=9.0, fontweight="bold", color=PETROL,
    )

    # Panel B: Learned Vector Field at Epoch 600
    ax = axes[0, 1]
    vf = data["epoch_snapshots"]["600"]["vector_field_uncond"]
    ax.scatter(tp[tl == 0, 0], tp[tl == 0, 1], s=14, color=PETROL, alpha=0.28)
    ax.scatter(tp[tl == 1, 0], tp[tl == 1, 1], s=14, color=AMBER, alpha=0.28)
    ax.quiver(vf["x"], vf["y"], vf["dx"], vf["dy"], color=TEAL, scale=14, width=0.006, alpha=0.92)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_title(
        "B · Learned Vector Field −ε̂ (Epoch 600)" if en else "B · Gelerntes Pfeilfeld −ε̂ (Epoche 600)",
        fontsize=11.5, fontweight="bold", color=PETROL, pad=7,
    )
    ax.set_xticks([])
    ax.set_yticks([])

    # Panel C: Reverse Denoising t=50 -> t=0 (Unconditional)
    ax = axes[1, 0]
    p50 = np.array(data["inference_runs"]["uncond_w0.0"]["50"])
    p0 = np.array(data["inference_runs"]["uncond_w0.0"]["0"])
    ax.scatter(p50[:, 0], p50[:, 1], s=18, color=LIGHT_SLATE, alpha=0.65, label="t = 50 (starting noise)" if en else "t = 50 (Start-Rauschen)")
    ax.scatter(p0[:, 0], p0[:, 1], s=24, color=TEAL, alpha=0.92, label="t = 0 (50 denoising steps)" if en else "t = 0 (50 Schritte entrauscht)")
    ax.set_xlim(-2.3, 2.3)
    ax.set_ylim(-2.3, 2.3)
    ax.set_title(
        "C · Unconditional Inference: t = 50 → t = 0" if en else "C · Inferenz ohne Prompt: t = 50 → t = 0",
        fontsize=11.5, fontweight="bold", color=PETROL, pad=7,
    )
    ax.legend(loc="lower left", fontsize=9.0, frameon=True, facecolor="#ffffff")
    ax.set_xticks([])
    ax.set_yticks([])

    # Panel D: Classifier-Free Guidance (Class A vs. Class B at w = 3.0)
    ax = axes[1, 1]
    c0 = np.array(data["inference_runs"]["class0_w3.0"]["0"])
    c1 = np.array(data["inference_runs"]["class1_w3.0"]["0"])
    ax.scatter(c0[:, 0], c0[:, 1], s=22, color=PETROL, alpha=0.9, label="Prompt A · upper moon (w = 3.0)" if en else "Prompt A · oberer Mond (w = 3,0)")
    ax.scatter(c1[:, 0], c1[:, 1], s=22, color=AMBER, alpha=0.9, label="Prompt B · lower moon (w = 3.0)" if en else "Prompt B · unterer Mond (w = 3,0)")
    ax.set_xlim(-2.3, 2.3)
    ax.set_ylim(-2.3, 2.3)
    ax.set_title(
        "D · Prompt Steering via CFG (w = 3.0)" if en else "D · Prompt-Steuerung per CFG (w = 3,0)",
        fontsize=11.5, fontweight="bold", color=PETROL, pad=7,
    )
    ax.legend(loc="lower left", fontsize=9.0, frameon=True, facecolor="#ffffff")
    ax.set_xticks([])
    ax.set_yticks([])

    fig.tight_layout(pad=1.35)
    save_fig(fig, "11-diffusion-2d-training-inferenz.png", lang)


def fig4_noise_schedule_und_bild(lang: str) -> None:
    """Echtes Forward-Rauschen auf der Puente Romano + Linear vs. Cosine Schedule (ohne Quellen im Bild)."""
    en = lang == "en"
    data = json.loads((SRC_DIR / "vl11_diffusion_data.json").read_text(encoding="utf-8"))
    sc = data["schedules_1000"]

    im = Image.open(IMG_CORDOBA).convert("RGB")
    w, h = im.size
    crop = im.crop((int(w * 0.05), int(h * 0.16), int(w * 0.95), int(h * 0.92)))
    crop = crop.resize((320, 180), Image.Resampling.LANCZOS)
    x0 = (np.asarray(crop, dtype=np.float32) / 127.5) - 1.0
    rng = np.random.default_rng(42)
    eps = rng.normal(0.0, 1.0, size=x0.shape).astype(np.float32)

    fig = plt.figure(figsize=(12.6, 5.15))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[0.88, 1.05], hspace=0.40)
    gs_top = gs_outer[0].subgridspec(1, 6, wspace=0.10)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.40)

    sample_idx = [0, 20, 40, 60, 80, 100]
    for col, idx in enumerate(sample_idx):
        ax = fig.add_subplot(gs_top[0, col])
        t_val = sc["t"][idx]
        ab = sc["cosine_alpha_bar"][idx]
        xt = np.sqrt(ab) * x0 + np.sqrt(max(1.0 - ab, 0.0)) * eps
        img_show = np.clip((xt + 1.0) * 0.5, 0.0, 1.0)
        ax.imshow(img_show)
        ab_str = f"{ab:.2f}" if en else f"{ab:.2f}".replace(".", ",")
        ax.set_title(f"t = {t_val}\n" + r"$\bar{\alpha}_t = $" + ab_str, fontsize=9.2, fontweight="bold", color=PETROL if col == 0 else SLATE, pad=4)
        ax.axis("off")

    fig.text(
        0.50, 0.962,
        "Forward Process (Training: adding noise, t = 0 → 999)  ──────────────────────────────▶" if en
        else "Forward-Prozeß (Training: Rauschen addieren, t = 0 → 999)  ──────────────────────────────▶",
        ha="center", va="center", fontsize=9.6, fontweight="bold", color=AMBER,
    )
    fig.text(
        0.50, 0.562,
        "◀──────────────────────────────  Reverse Process (Inference: stepwise denoising, t = 999 → 0)" if en
        else "◀──────────────────────────────  Reverse-Prozeß (Inferenz: Schrittweises Entrauschen, t = 999 → 0)",
        ha="center", va="center", fontsize=9.6, fontweight="bold", color=TEAL,
    )

    ax_l = fig.add_subplot(gs_bot[0, 0])
    ax_l.plot(sc["t"], sc["linear_alpha_bar"], color=AMBER, lw=2.3, label="Linear Schedule" if en else "Linear-Schedule")
    ax_l.plot(sc["t"], sc["cosine_alpha_bar"], color=TEAL, lw=2.5, label="Cosine Schedule" if en else "Cosine-Schedule")
    ax_l.axvline(500, color=SLATE, ls="--", lw=1.1)
    ax_l.annotate(
        "Linear: barely any\nsignal left at t = 500!" if en else "Linear: bei t = 500\nkaum noch Signal!",
        xy=(500, sc["linear_alpha_bar"][50]), xytext=(20, 0.06),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4), fontsize=8.4, fontweight="bold", color=AMBER,
    )
    ax_l.set_xlabel(
        "Noise timestep t (0 = original → 999 = pure noise)" if en
        else "Rausch-Zeitschritt t (0 = Original → 999 = reines Rauschen)",
        fontsize=9.0,
    )
    ax_l.set_ylabel(r"Signal retention $\bar{\alpha}_t$" if en else r"Signalanteil $\bar{\alpha}_t$", fontsize=9.2)
    ax_l.yaxis.set_major_formatter(fmt_num(2, lang))
    ax_l.set_title(
        r"A · Signal Retention $\bar{\alpha}_t$ in the Forward Process" if en
        else r"A · Signalanteil $\bar{\alpha}_t$ im Forward-Prozeß",
        fontsize=10.5, fontweight="bold", color=PETROL, pad=8,
    )
    ax_l.legend(loc="upper right", fontsize=8.6)

    ax_r = fig.add_subplot(gs_bot[0, 1])
    spaces = (
        ["Pixel space\n(512×512×3)", "Latent space\n(64×64×4 · VAE)"]
        if en else
        ["Pixelraum\n(512×512×3)", "Latent-Raum\n(64×64×4 · VAE)"]
    )
    vals = [786432, 16384]
    ax_r.barh(spaces, vals, color=[SLATE, TEAL], height=0.46)
    ax_r.set_xlabel("Numeric values per diffusion step" if en else "Zahlenwerte pro Diffusionsschritt", fontsize=9.0)
    ax_r.set_xlim(0, 1180000)
    ax_r.set_xticks([0, 200000, 400000, 600000, 800000, 1000000])
    ax_r.set_xticklabels(["0", "200k", "400k", "600k", "800k", "1.0M" if en else "1,0 Mio."])
    ax_r.set_title(
        "B · The 48× Efficiency Trick (Latent Diffusion)" if en
        else "B · Der 48×-Effizienztrick (Latent Diffusion)",
        fontsize=10.5, fontweight="bold", color=PETROL, pad=8,
    )
    ax_r.invert_yaxis()
    ax_r.text(vals[0] + 18000, 0, "786,432 values" if en else "786.432 Werte", va="center", fontsize=9.3, fontweight="bold", color=SLATE)
    ax_r.text(vals[1] + 18000, 1, "16,384 values (48× smaller!)" if en else "16.384 Werte (48× kleiner!)", va="center", fontsize=9.3, fontweight="bold", color=TEAL)

    save_fig(fig, "11-diffusion-noise-schedule.png", lang)


def build_prompt_comparison_bibliothek(lang: str) -> None:
    """Direkter Nebeneinander-Vergleich Bibliothek (6-Wort-Prompt vs. JSON-Prompt, ohne Quellen-Footer im Bild)."""
    en = lang == "en"
    im_a = Image.open(RAW_CROPS / "bib_vague.jpg").convert("RGB")
    im_b = Image.open(RAW_CROPS / "bib_json.jpg").convert("RGB")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.55))
    ax1.imshow(im_a)
    ax1.set_title(
        'A · Vague 6-Word Prompt\n"A student studies in a library."' if en
        else "A · Vager 6-Wort-Prompt\n„Eine Studentin lernt in einer Bibliothek.“",
        fontsize=11, fontweight="bold", color=SLATE, pad=8,
    )
    ax1.axis("off")

    ax2.imshow(im_b)
    ax2.set_title(
        "B · Structured JSON Prompt\n(85mm f/1.8, green brass lamp, 35mm film, focus on math notebook)" if en
        else "B · Strukturierter JSON-Prompt\n(85mm f/1.8, grüne Messinglampe, 35mm-Film, Fokus Mathe-Heft)",
        fontsize=10.5 if en else 11, fontweight="bold", color=TEAL, pad=8,
    )
    ax2.axis("off")

    fig.tight_layout(w_pad=1.4)
    tmp_png = SRC_DIR / f"_tmp_bib_cmp_{lang}.png"
    fig.savefig(tmp_png, dpi=150, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    im_cmp = Image.open(tmp_png).convert("RGB")
    save_pil_jpg(im_cmp, "11-prompt-vergleich-bibliothek.jpg", lang, quality=88)
    tmp_png.unlink(missing_ok=True)


def fig5_style_transfer_lindau(lang: str) -> None:
    """Slide- (1x3) & Webbook-Version (2 oben + 1 unten) fuer PyTorch Neural Style Transfer ohne Quellen im Bild."""
    en = lang == "en"
    im_c = Image.open(RAW_CROPS / "lindau_content.jpg").convert("RGB")
    im_s = Image.open(RAW_CROPS / "vangogh_style.jpg").convert("RGB")
    im_o = Image.open(RAW_CROPS / "lindau_stylized.jpg").convert("RGB")

    # Slide version (1x3)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.4, 3.85))
    ax1.imshow(im_c)
    ax1.set_title(
        "1 · Content Image\nLindau Harbor (Lake Constance & MS Schwaben)" if en
        else "1 · Inhaltsbild\nLindauer Hafen (Bodensee & MS Schwaben)",
        fontsize=10.5 if en else 10.8, fontweight="bold", color=PETROL, pad=8,
    )
    ax1.axis("off")

    ax2.imshow(im_s)
    ax2.set_title(
        "2 · Style Image\nStarry Night Over the Rhône" if en
        else "2 · Stilbild\nSternennacht über der Rhône",
        fontsize=10.8, fontweight="bold", color=AMBER, pad=8,
    )
    ax2.axis("off")

    ax3.imshow(im_o)
    ax3.set_title(
        "3 · Neural Style Transfer\nOptimized Output (PyTorch VGG19)" if en
        else "3 · Neural Style Transfer\nOptimiertes Ergebnis (PyTorch VGG19)",
        fontsize=10.8, fontweight="bold", color=TEAL, pad=8,
    )
    ax3.axis("off")

    fig.tight_layout(w_pad=1.2)
    tmp_png = SRC_DIR / f"_tmp_st_{lang}.png"
    fig.savefig(tmp_png, dpi=150, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    im_out = Image.open(tmp_png).convert("RGB")
    save_pil_jpg(im_out, "11-style-transfer-lindau.jpg", lang, quality=88)
    tmp_png.unlink(missing_ok=True)

    # Webbook version (2 top -> 1 large bottom)
    fig2 = plt.figure(figsize=(11.4, 8.2), facecolor="#ffffff")
    ax_tl = fig2.add_axes([0.04, 0.56, 0.43, 0.37])
    ax_tr = fig2.add_axes([0.53, 0.56, 0.43, 0.37])
    ax_bot = fig2.add_axes([0.22, 0.03, 0.56, 0.40])

    ax_tl.imshow(im_c)
    ax_tl.set_title(
        "1 · Content Image\nLindau Harbor (Lake Constance, Lion, MS Schwaben & Lighthouse)" if en
        else "1 · Inhaltsbild\nLindauer Hafen (Bodensee, Löwe, MS Schwaben & Leuchtturm)",
        fontsize=10.6 if en else 11.0, fontweight="bold", color=PETROL, pad=8,
    )
    ax_tl.axis("off")

    ax_tr.imshow(im_s)
    ax_tr.set_title(
        "2 · Style Image\nStarry Night Over the Rhône" if en
        else "2 · Stilbild\nSternennacht über der Rhône",
        fontsize=11.0, fontweight="bold", color=AMBER, pad=8,
    )
    ax_tr.axis("off")

    ax_bot.imshow(im_o)
    ax_bot.set_title(
        "3 · Output: Neural Style Transfer (PyTorch VGG19)" if en
        else "3 · Ergebnis: Neural Style Transfer (PyTorch VGG19)",
        fontsize=11.6, fontweight="bold", color=TEAL, pad=8,
    )
    ax_bot.axis("off")

    arr_l = FancyArrowPatch(
        (0.27, 0.555), (0.43, 0.468),
        transform=fig2.transFigure,
        arrowstyle="-|>,head_length=8,head_width=5",
        color=PETROL, lw=2.6,
    )
    arr_r = FancyArrowPatch(
        (0.73, 0.555), (0.57, 0.468),
        transform=fig2.transFigure,
        arrowstyle="-|>,head_length=8,head_width=5",
        color=AMBER, lw=2.6,
    )
    fig2.patches.extend([arr_l, arr_r])

    fig2.text(
        0.18, 0.502,
        "Content\n(deep VGG19 layers)" if en else "Inhalt\n(tiefe VGG19-Schichten)",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=PETROL,
        bbox=dict(boxstyle="round,pad=0.32", fc="#eff6ff", ec=PETROL, lw=1.2),
    )
    fig2.text(
        0.81, 0.502,
        "Style\n(Gram matrices)" if en else "Stil\n(Gram-Matrizen)",
        ha="center", va="center", fontsize=9.8, fontweight="bold", color=AMBER,
        bbox=dict(boxstyle="round,pad=0.32", fc="#fffbeb", ec=AMBER, lw=1.2),
    )

    tmp_book = SRC_DIR / f"_tmp_st_book_{lang}.png"
    fig2.savefig(tmp_book, dpi=150, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig2)
    im_book = Image.open(tmp_book).convert("RGB")
    save_pil_jpg(im_book, "11-style-transfer-lindau-book.jpg", lang, quality=88)
    tmp_book.unlink(missing_ok=True)


def generate_for_lang(lang: str) -> None:
    print(f"[VL11 Figures] Generating Matplotlib figures & image comparisons ({lang}) ...")
    fig1_halluzination_paradoxon(lang)
    fig2_grounding_vergleich(lang)
    fig3_diffusion_2d(lang)
    fig4_noise_schedule_und_bild(lang)
    fig5_style_transfer_lindau(lang)
    build_prompt_comparison_bibliothek(lang)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lecture 11 Matplotlib figures & composites (DE/EN).")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        generate_for_lang(lang)
    print("[VL11 Figures] Done.")


if __name__ == "__main__":
    main()
