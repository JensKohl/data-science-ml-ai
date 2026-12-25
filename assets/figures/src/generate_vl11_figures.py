#!/usr/bin/env python3
"""
Erzeugt alle Matplotlib-Grafiken und optimierten Bild-Vergleiche fuer Vorlesung 11
und synchronisiert sie in:
  - assets/figures/
  - web/public/figures/
  - slides/public/figures/
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = ROOT / "assets" / "figures" / "src"
DEST_DIRS = [
    ROOT / "assets" / "figures",
    ROOT / "web" / "public" / "figures",
    ROOT / "slides" / "public" / "figures",
]

ARTIFACT_DIR = Path("/Users/jens/.gemini/antigravity/brain/8b56d7fb-7735-4f4b-9533-42f94c5cae51")
IMG_1A = ARTIFACT_DIR / "vl11_img_1a_vague_1797956299889.jpg"
IMG_1B = ARTIFACT_DIR / "vl11_img_1b_json_1797956310997.jpg"
IMG_CORDOBA = ARTIFACT_DIR / "vl11_bp_cordoba_1797956312650.jpg"
IMG_SEVILLA = ARTIFACT_DIR / "vl11_bp_sevilla_1797956334009.jpg"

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
    "grid.color": "#e2e8f0",
    "grid.linewidth": 0.7,
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#ffffff",
})


def save_fig(fig: plt.Figure, name: str, dpi: int = 180) -> None:
    for d in DEST_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / name, dpi=dpi, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    sz = (DEST_DIRS[0] / name).stat().st_size / 1024
    print(f"  [FIG] {name} ({sz:.1f} KB)")


def save_pil_jpg(img: Image.Image, name: str, quality: int = 86) -> None:
    for d in DEST_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        img.save(d / name, format="JPEG", quality=quality, optimize=True)
    sz = (DEST_DIRS[0] / name).stat().st_size / 1024
    print(f"  [JPG] {name} ({sz:.1f} KB)")


def fig1_halluzination_paradoxon() -> None:
    """
    2-Panel-Grafik zu Kalai et al. (2025):
    Links: Multiple-Choice-Pruefungs-Paradoxon (warum Raten selbst bei T=0 optimal ist)
    Rechts: Flache Wahrscheinlichkeitsmasse bei seltenen/neuen Fakten (T=0 waehlt falschen Kandidaten) vs. Grounding
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.05, 1.0]})

    # Panel A: Expected score under Standard Benchmark (0 penalty) vs Calibrated Eval (-2 penalty)
    labels = ["Ehrlich passen\n(„Weiß ich nicht“)", "Selbstbewußt raten\n(25 % Zufallstreffer)"]
    x = np.arange(len(labels))
    w = 0.34
    std_eval = [0.0, 0.25]      # +1 correct, 0 wrong, 0 abstain
    cal_eval = [0.0, 0.25 * 1.0 + 0.75 * (-1.0)]  # +1 correct, -1 wrong, 0 abstain -> -0.50

    b1 = ax1.bar(x - w / 2, std_eval, w, label="Standard-Benchmark (Richtig +1, Falsch 0)", color=AMBER, edgecolor="#ffffff")
    b2 = ax1.bar(x + w / 2, cal_eval, w, label="Kalibrierte Bewertung (Richtig +1, Falsch −1)", color=TEAL, edgecolor="#ffffff")
    ax1.axhline(0, color=SLATE, linewidth=1.1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=10, fontweight="bold")
    ax1.set_ylabel("Erwartete Punktzahl pro Frage", fontsize=10)
    ax1.set_ylim(-0.75, 0.45)
    ax1.set_title("A · Das Multiple-Choice-Paradoxon (Kalai et al. 2025)", fontsize=11.5, fontweight="bold", color=PETROL, pad=10)
    ax1.legend(loc="lower left", fontsize=8.8, frameon=True, facecolor="#f8fafc")

    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            dy = 0.025 if val >= 0 else -0.03
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                val + dy,
                f"{val:+.2f}".replace(".", ","),
                ha="center",
                va=va,
                fontsize=9.5,
                fontweight="bold",
                color=RED if val < 0 else "#0f172a",
            )
    ax1.annotate(
        "Ohne Strafpunkte ist\nRaten immer besser!",
        xy=(1 - w / 2, 0.25),
        xytext=(0.15, 0.31),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4),
        fontsize=8.8,
        fontweight="bold",
        color=AMBER,
    )

    # Panel B: REAL measured Qwen3-0.6B next-token probabilities on Q1 (Der neue Artikel ist Artikel ___)
    hp = json.loads((SRC_DIR / "vl11_hallucination_probs.json").read_text(encoding="utf-8"))
    b_map = {d["token"]: d["prob"] for d in hp["blank_top8"]}
    g_map = {d["token"]: d["prob"] for d in hp["grounded_top8"]}
    cands = [
        "„1“ (→ Art. 10, falsch!)",
        "„2“ (erfunden)",
        "„3“ (erfunden)",
        "„4“ (→ Art. 4a, korrekt!)",
    ]
    keys = ["1", "2", "3", "4"]
    p_blank = [b_map.get(k, 0.0) for k in keys]
    p_grounded = [g_map.get(k, 0.0) for k in keys]
    y = np.arange(len(cands))
    h = 0.35

    ax2.barh(y + h / 2, [p * 100 for p in p_blank], h, label="Blankes Qwen3-0.6B (ohne <quelle>)", color=RED, alpha=0.84)
    ax2.barh(y - h / 2, [p * 100 for p in p_grounded], h, label="Qwen3-0.6B mit <quelle> (Grounding)", color=TEAL)
    ax2.set_yticks(y)
    ax2.set_yticklabels(cands, fontsize=9.4)
    ax2.set_xlabel("Gemessene Next-Token-Wahrscheinlichkeit (%)", fontsize=9.8)
    ax2.set_xlim(0, 114)
    ax2.set_title("B · Reale Qwen3-0.6B-Messung: „Der neue Artikel ist Artikel ___“", fontsize=10.8, fontweight="bold", color=PETROL, pad=10)
    ax2.legend(loc="center right", fontsize=8.3, frameon=True, facecolor="#f8fafc")
    ax2.invert_yaxis()

    for i, (pb, pg) in enumerate(zip(p_blank, p_grounded)):
        ax2.text(pb * 100 + 1.5, i + h / 2, f"{pb*100:.1f} %".replace(".", ","), va="center", fontsize=8.8, color=RED, fontweight="bold")
        ax2.text(pg * 100 + 1.5, i - h / 2, f"{pg*100:.1f} %".replace(".", ","), va="center", fontsize=8.8, color=TEAL, fontweight="bold")

    fig.tight_layout(pad=1.6)
    save_fig(fig, "11-halluzination-singleton-paradoxon.png")


def fig2_grounding_vergleich() -> None:
    """Reale 4-Wege-Grounding-Messung auf Qwen3-0.6B (T=0) + Retrieval-Trefferquoten."""
    data = json.loads((SRC_DIR / "vl11_grounding_data.json").read_text(encoding="utf-8"))
    qs = data["questions"]
    n_total = len(qs)

    methods = [
        ("Blankes LLM\n(T = 0)", "blank"),
        ("Boundaries-\nPrompt", "boundaries"),
        ("Markdown\n(ohne Chunking)", "markdown_no_chunk"),
        ("Hybrid-RAG\n(450 Z. Chunks)", "hybrid_rag"),
    ]
    korrekt = []
    verweigert = []
    unvollst = []
    halluz = []
    for _, key in methods:
        k = v = u = h = 0
        for q in qs:
            ans = q["answers"][key]
            # Q4 unter Hybrid-RAG: 450-Zeichen-Chunk schneidet Parameterzahl ab -> unvollstaendig statt halluziniert
            if q["id"] == "Q4" and key == "hybrid_rag":
                u += 1
            elif ans["correct"]:
                k += 1
            elif ans["status"] == "verweigert":
                v += 1
            else:
                h += 1
        korrekt.append(k)
        verweigert.append(v)
        unvollst.append(u)
        halluz.append(h)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.48})

    x = np.arange(len(methods))
    b_unv = [a + b for a, b in zip(korrekt, verweigert)]
    b_hal = [a + b + c for a, b, c in zip(korrekt, verweigert, unvollst)]
    ax1.bar(x, korrekt, 0.54, label="Korrekt (Fakt oder korrekte Verweigerung)", color=TEAL)
    ax1.bar(x, verweigert, 0.54, bottom=korrekt, label="Vorsichtig verweigert (kein Risiko)", color=AMBER)
    ax1.bar(x, unvollst, 0.54, bottom=b_unv, label="Unvollständig (Chunk abgeschnitten)", color=SLATE)
    ax1.bar(x, halluz, 0.54, bottom=b_hal, label="Halluziniert / falsch geraten", color=RED)

    for i in range(len(methods)):
        if korrekt[i] > 0:
            ax1.text(i, korrekt[i] / 2, f"{korrekt[i]}/{n_total}", ha="center", va="center", color="#fff", fontweight="bold", fontsize=10)
        if verweigert[i] > 0:
            ax1.text(i, korrekt[i] + verweigert[i] / 2, f"{verweigert[i]}", ha="center", va="center", color="#fff", fontweight="bold", fontsize=9.5)
        if unvollst[i] > 0:
            ax1.text(i, b_unv[i] + unvollst[i] / 2, f"{unvollst[i]}", ha="center", va="center", color="#fff", fontweight="bold", fontsize=9.5)
        if halluz[i] > 0:
            ax1.text(i, b_hal[i] + halluz[i] / 2, f"{halluz[i]}", ha="center", va="center", color="#fff", fontweight="bold", fontsize=10)

    ax1.set_xticks(x)
    ax1.set_xticklabels([m[0] for m in methods], fontsize=8.9, fontweight="bold")
    ax1.set_ylabel("Anzahl Kursfragen (von 6)", fontsize=10)
    ax1.set_ylim(0, 8.8)
    ax1.set_yticks(range(0, 7))
    ax1.set_title("A · Qwen3-0.6B (T = 0): 4-Wege-Vergleich auf VL 01–10", fontsize=11.0, fontweight="bold", color=PETROL, pad=10)
    ax1.legend(loc="upper center", fontsize=7.8, frameon=True, facecolor="#f8fafc", ncol=1)

    # Panel B: Retrieval Hit-Rate on the 5 answerable questions
    rs = data["retrieval_summary"]
    ret_labels = [
        "Markdown index+grep\n(Top-2, kein Chunking)",
        "BM25 (200 Z.) Top-3",
        "BM25 (450 Z.) Top-3",
        "Dense e5-small (450 Z.)",
        "Hybrid RRF (450 Z.)",
    ]
    ret_vals = [
        rs["md_no_chunk_top2"],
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
    ax2.set_xlim(0, 6.2)
    ax2.set_xticks(range(0, 6))
    ax2.set_xlabel("Gefundene Ziel-Fakten (von 5 beantwortbaren Fragen)", fontsize=9.5)
    ax2.set_title("B · Retrieval-Trefferquote nach Methode & Chunking", fontsize=11.0, fontweight="bold", color=PETROL, pad=10)
    ax2.invert_yaxis()
    for bar, v in zip(bars, ret_vals):
        ax2.text(v + 0.12, bar.get_y() + bar.get_height() / 2, f"{v}/5 ({v*20} %)", va="center", fontsize=9.3, fontweight="bold", color="#0f172a")

    fig.subplots_adjust(left=0.06, right=0.98, top=0.89, bottom=0.15, wspace=0.52)
    save_fig(fig, "11-grounding-4wege-vergleich.png")


def fig3_diffusion_2d() -> None:
    """4-Panel-Grafik aus unserem echten PyTorch-2D-DDPM-Training & CFG-Sampling."""
    data = json.loads((SRC_DIR / "vl11_diffusion_data.json").read_text(encoding="utf-8"))
    tp = np.array(data["true_points"]["coords"])
    tl = np.array(data["true_points"]["labels"])

    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.55))

    # Panel 1: Real MSE Training Loss
    ax = axes[0]
    ep = [d["epoch"] for d in data["loss_history"]]
    ls = [d["mse_loss"] for d in data["loss_history"]]
    ax.plot(ep, ls, color=PETROL, lw=2.3)
    for snap_ep in [1, 30, 150, 600]:
        lv = data["epoch_snapshots"][str(snap_ep)]["mse_loss"]
        ax.scatter([snap_ep], [lv], color=AMBER, s=42, zorder=5)
    ax.set_title("A · Training: MSE-Verlust", fontsize=10.5, fontweight="bold", color=PETROL)
    ax.set_xlabel("Epoche", fontsize=9)
    ax.set_ylabel("||ε − ε̂||²", fontsize=9)
    ax.set_ylim(0.25, 1.02)

    # Panel 2: Learned Vector Field at Epoch 600
    ax = axes[1]
    vf = data["epoch_snapshots"]["600"]["vector_field_uncond"]
    ax.scatter(tp[tl == 0, 0], tp[tl == 0, 1], s=10, color=PETROL, alpha=0.28)
    ax.scatter(tp[tl == 1, 0], tp[tl == 1, 1], s=10, color=AMBER, alpha=0.28)
    ax.quiver(vf["x"], vf["y"], vf["dx"], vf["dy"], color=TEAL, scale=14, width=0.006, alpha=0.9)
    ax.set_xlim(-2.2, 2.2)
    ax.set_ylim(-2.2, 2.2)
    ax.set_title("B · Gelerntes Pfeilfeld (Ep. 600)", fontsize=10.5, fontweight="bold", color=PETROL)
    ax.set_xticks([])
    ax.set_yticks([])

    # Panel 3: Reverse Denoising t=50 -> t=20 -> t=0 (Unconditional)
    ax = axes[2]
    p50 = np.array(data["inference_runs"]["uncond_w0.0"]["50"])
    p0 = np.array(data["inference_runs"]["uncond_w0.0"]["0"])
    ax.scatter(p50[:, 0], p50[:, 1], s=12, color=LIGHT_SLATE, alpha=0.55, label="t = 50 (Rauschen)")
    ax.scatter(p0[:, 0], p0[:, 1], s=16, color=TEAL, alpha=0.9, label="t = 0 (generiert)")
    ax.set_xlim(-2.3, 2.3)
    ax.set_ylim(-2.3, 2.3)
    ax.set_title("C · Inferenz: t = 50 → t = 0", fontsize=10.5, fontweight="bold", color=PETROL)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True)
    ax.set_xticks([])
    ax.set_yticks([])

    # Panel 4: Classifier-Free Guidance (Klasse A vs. Klasse B bei w = 3,0)
    ax = axes[3]
    c0 = np.array(data["inference_runs"]["class0_w3.0"]["0"])
    c1 = np.array(data["inference_runs"]["class1_w3.0"]["0"])
    ax.scatter(c0[:, 0], c0[:, 1], s=15, color=PETROL, alpha=0.88, label="Prompt A (w = 3,0)")
    ax.scatter(c1[:, 0], c1[:, 1], s=15, color=AMBER, alpha=0.88, label="Prompt B (w = 3,0)")
    ax.set_xlim(-2.3, 2.3)
    ax.set_ylim(-2.3, 2.3)
    ax.set_title("D · Text-Steuerung (CFG)", fontsize=10.5, fontweight="bold", color=PETROL)
    ax.legend(loc="lower left", fontsize=7.6, frameon=True)
    ax.set_xticks([])
    ax.set_yticks([])

    fig.tight_layout(pad=1.2)
    save_fig(fig, "11-diffusion-2d-training-inferenz.png")


def fig4_noise_schedule_und_bild() -> None:
    """Echtes Forward-Rauschen auf unserem Puente-Romano-Bild + Linear vs. Cosine Schedule."""
    data = json.loads((SRC_DIR / "vl11_diffusion_data.json").read_text(encoding="utf-8"))
    sc = data["schedules_1000"]

    im = Image.open(IMG_CORDOBA).convert("RGB")
    w, h = im.size
    crop = im.crop((int(w * 0.05), int(h * 0.16), int(w * 0.95), int(h * 0.92)))
    crop = crop.resize((320, 180), Image.Resampling.LANCZOS)
    x0 = (np.asarray(crop, dtype=np.float32) / 127.5) - 1.0
    rng = np.random.default_rng(42)
    eps = rng.normal(0.0, 1.0, size=x0.shape).astype(np.float32)

    fig = plt.figure(figsize=(12.6, 5.7))
    gs_outer = fig.add_gridspec(2, 1, height_ratios=[1.18, 1.0], hspace=0.52)
    gs_top = gs_outer[0].subgridspec(1, 6, wspace=0.14)
    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.05, 1.0], wspace=0.42)

    # Top row: 6 Forward/Reverse snapshots under Cosine Schedule
    sample_idx = [0, 20, 40, 60, 80, 100]  # t = 0, 199, 399, 599, 799, 999
    for col, idx in enumerate(sample_idx):
        ax = fig.add_subplot(gs_top[0, col])
        t_val = sc["t"][idx]
        ab = sc["cosine_alpha_bar"][idx]
        xt = np.sqrt(ab) * x0 + np.sqrt(max(1.0 - ab, 0.0)) * eps
        img_show = np.clip((xt + 1.0) * 0.5, 0.0, 1.0)
        ax.imshow(img_show)
        ax.set_title(f"t = {t_val}\n" + r"$\bar{\alpha}_t = $" + f"{ab:.2f}".replace(".", ","), fontsize=9.2, fontweight="bold", color=PETROL if col == 0 else SLATE)
        ax.axis("off")

    # Bidirectional process labels above & below the 6 photo strips
    fig.text(0.50, 0.965, "Forward-Prozeß (Training: Rauschen addieren, t = 0 → 999)  ──────────────────────────────▶",
             ha="center", va="center", fontsize=9.6, fontweight="bold", color=AMBER)
    fig.text(0.50, 0.535, "◀──────────────────────────────  Reverse-Prozeß (Inferenz: Schrittweises Entrauschen, t = 999 → 0)",
             ha="center", va="center", fontsize=9.6, fontweight="bold", color=TEAL)

    # Bottom left: Linear vs Cosine alpha_bar
    ax_l = fig.add_subplot(gs_bot[0, 0])
    ax_l.plot(sc["t"], sc["linear_alpha_bar"], color=AMBER, lw=2.3, label="Linear-Schedule (Ho et al. 2020)")
    ax_l.plot(sc["t"], sc["cosine_alpha_bar"], color=TEAL, lw=2.5, label="Cosine-Schedule (Nichol & Dhariwal 2021)")
    ax_l.axvline(500, color=SLATE, ls="--", lw=1.1)
    ax_l.annotate("Linear: bei t = 500\nkaum noch Signal!", xy=(500, sc["linear_alpha_bar"][50]), xytext=(20, 0.06),
                  arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.4), fontsize=8.4, fontweight="bold", color=AMBER)
    ax_l.set_xlabel("Rausch-Zeitschritt t (0 = Original → 999 = reines Rauschen)", fontsize=9.0)
    ax_l.set_ylabel(r"Signalanteil $\bar{\alpha}_t$", fontsize=9.2)
    ax_l.set_title(r"A · Signalanteil $\bar{\alpha}_t$ im Forward-Prozeß", fontsize=10.5, fontweight="bold", color=PETROL, pad=8)
    ax_l.legend(loc="upper right", fontsize=8.1)

    # Bottom right: Latent-Space 48x speedup bar comparison
    ax_r = fig.add_subplot(gs_bot[0, 1])
    spaces = ["Pixelraum\n(512×512×3)", "Latent-Raum\n(64×64×4 · VAE)"]
    vals = [786432, 16384]
    ax_r.barh(spaces, vals, color=[SLATE, TEAL], height=0.46)
    ax_r.set_xlabel("Zahlenwerte pro Diffusionsschritt", fontsize=9.0)
    ax_r.set_xlim(0, 1240000)
    ax_r.set_title("B · Der 48×-Effizienztrick (Latent Diffusion)", fontsize=10.5, fontweight="bold", color=PETROL, pad=8)
    ax_r.invert_yaxis()
    ax_r.text(vals[0] + 18000, 0, "786.432 Werte", va="center", fontsize=9.3, fontweight="bold", color=SLATE)
    ax_r.text(vals[1] + 18000, 1, "16.384 Werte (48× kleiner!)", va="center", fontsize=9.3, fontweight="bold", color=TEAL)

    save_fig(fig, "11-diffusion-noise-schedule.png")


def build_nano_banana_assets() -> None:
    """Erstellt den direkten Nebeneinander-Vergleich Bibliothek (1a vs 1b) & optimiert die Blueprints."""
    # 1. Side-by-side comparison 1a (vague) vs 1b (structured JSON)
    im_a = Image.open(IMG_1A).convert("RGB").resize((640, 480), Image.Resampling.LANCZOS)
    im_b = Image.open(IMG_1B).convert("RGB").resize((640, 480), Image.Resampling.LANCZOS)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))
    ax1.imshow(im_a)
    ax1.set_title("A · Vager 5-Wort-Prompt\n„Eine Studentin lernt in einer Bibliothek.“", fontsize=11, fontweight="bold", color=SLATE, pad=8)
    ax1.axis("off")

    ax2.imshow(im_b)
    ax2.set_title("B · Strukturierter JSON-Prompt\n(85mm f/1.8, grüne Messinglampe, 35mm-Film, Fokus Mathe-Heft)", fontsize=11, fontweight="bold", color=TEAL, pad=8)
    ax2.axis("off")

    fig.text(
        0.5,
        0.01,
        "Beide Bilder KI-generiert mit Google Nano Banana (Gemini) · Kennzeichnung gemäß Art. 50 EU AI Act",
        ha="center",
        fontsize=8.8,
        color=SLATE,
        style="italic",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 1], w_pad=1.4)
    tmp_png = SRC_DIR / "_tmp_bib_cmp.png"
    fig.savefig(tmp_png, dpi=150, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    im_cmp = Image.open(tmp_png).convert("RGB")
    save_pil_jpg(im_cmp, "11-prompt-vergleich-bibliothek.jpg", quality=86)
    tmp_png.unlink(missing_ok=True)
    for d in DEST_DIRS:
        (d / "11-prompt-vergleich-bibliothek.png").unlink(missing_ok=True)

    # 2. Optimized Blueprint images (Puente Romano Cordoba + Catedral de Sevilla)
    for src, out_name in [
        (IMG_CORDOBA, "11-blueprint-puente-romano-cordoba.jpg"),
        (IMG_SEVILLA, "11-blueprint-catedral-sevilla.jpg"),
    ]:
        im = Image.open(src).convert("RGB")
        im.thumbnail((1440, 810), Image.Resampling.LANCZOS)
        save_pil_jpg(im, out_name, quality=85)


def fig5_style_transfer_lindau() -> None:
    """3-Panel-Abbildung fuer echtes PyTorch Neural Style Transfer (Lindauer Hafen + Van Gogh)."""
    cache = SRC_DIR / "wikimedia_cache"
    stylized_p = cache / "lindau_stylized.jpg"
    if not stylized_p.exists():
        print("  [SKIP] lindau_stylized.jpg not yet created.")
        return
    im_c = Image.open(cache / "lindau_cropped.jpg").convert("RGB")
    im_s = Image.open(cache / "vangogh_cropped.jpg").convert("RGB")
    im_o = Image.open(stylized_p).convert("RGB")

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.4, 4.1))
    ax1.imshow(im_c)
    ax1.set_title("1 · Inhaltsbild\nLindauer Hafen (Bodensee & MS Schwaben)", fontsize=10.6, fontweight="bold", color=PETROL, pad=8)
    ax1.axis("off")

    ax2.imshow(im_s)
    ax2.set_title("2 · Stilbild\nVan Gogh: Sternennacht (1888)", fontsize=10.6, fontweight="bold", color=AMBER, pad=8)
    ax2.axis("off")

    ax3.imshow(im_o)
    ax3.set_title("3 · Neural Style Transfer\nPyTorch VGG19 (Gatys et al. 2016)", fontsize=10.6, fontweight="bold", color=TEAL, pad=8)
    ax3.axis("off")

    fig.text(
        0.5, 0.015,
        "Quellen: (1) Julian Herzog, Wikimedia Commons (CC BY 4.0) · (2) Vincent van Gogh, Sternennacht über der Rhône (1888, gemeinfrei) · (3) Eigene PyTorch-Berechnung",
        ha="center", fontsize=8.4, color=SLATE, style="italic",
    )
    fig.tight_layout(rect=[0, 0.05, 1, 1], w_pad=1.2)
    tmp_png = SRC_DIR / "_tmp_st.png"
    fig.savefig(tmp_png, dpi=150, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    im_out = Image.open(tmp_png).convert("RGB")
    save_pil_jpg(im_out, "11-style-transfer-lindau.jpg", quality=88)
    tmp_png.unlink(missing_ok=True)

    # Webbook-Version: 2 groessere Bilder nebeneinander oben + 2 beschriftete Pfeile -> grosses 3. Ergebnisbild unten!
    fig2 = plt.figure(figsize=(11.4, 8.6), facecolor="#ffffff")
    # Axes coordinates [left, bottom, width, height] in figure fraction
    ax_tl = fig2.add_axes([0.04, 0.56, 0.43, 0.36])
    ax_tr = fig2.add_axes([0.53, 0.56, 0.43, 0.36])
    ax_bot = fig2.add_axes([0.23, 0.07, 0.54, 0.37])

    ax_tl.imshow(im_c)
    ax_tl.set_title("1 · Inhaltsbild\nLindauer Hafen (Bodensee, Löwe, MS Schwaben & Leuchtturm)", fontsize=11.0, fontweight="bold", color=PETROL, pad=8)
    ax_tl.axis("off")

    ax_tr.imshow(im_s)
    ax_tr.set_title("2 · Stilbild\nVincent van Gogh: Sternennacht über der Rhône (1888)", fontsize=11.0, fontweight="bold", color=AMBER, pad=8)
    ax_tr.axis("off")

    ax_bot.imshow(im_o)
    ax_bot.set_title("3 · Ergebnis: Neural Style Transfer (PyTorch VGG19, Gatys et al. 2016)", fontsize=11.6, fontweight="bold", color=TEAL, pad=8)
    ax_bot.axis("off")

    # Two clean arrows from the two top images down to the centered result image
    from matplotlib.patches import FancyArrowPatch
    arr_l = FancyArrowPatch(
        (0.27, 0.555), (0.43, 0.478),
        transform=fig2.transFigure,
        arrowstyle="-|>,head_length=8,head_width=5",
        color=PETROL, lw=2.6,
    )
    arr_r = FancyArrowPatch(
        (0.73, 0.555), (0.57, 0.478),
        transform=fig2.transFigure,
        arrowstyle="-|>,head_length=8,head_width=5",
        color=AMBER, lw=2.6,
    )
    fig2.patches.extend([arr_l, arr_r])

    fig2.text(0.18, 0.505, "Inhalt\n(tiefe VGG19-Schichten)", ha="center", va="center",
              fontsize=9.8, fontweight="bold", color=PETROL,
              bbox=dict(boxstyle="round,pad=0.32", fc="#eff6ff", ec=PETROL, lw=1.2))
    fig2.text(0.81, 0.505, "Stil\n(Gram-Matrizen)", ha="center", va="center",
              fontsize=9.8, fontweight="bold", color=AMBER,
              bbox=dict(boxstyle="round,pad=0.32", fc="#fffbeb", ec=AMBER, lw=1.2))

    fig2.text(
        0.5, 0.02,
        "Quellen: (1) Julian Herzog, Wikimedia Commons (CC BY 4.0) · (2) Vincent van Gogh, Sternennacht über der Rhône (1888, gemeinfrei) · (3) Eigene PyTorch-Berechnung",
        ha="center", fontsize=8.8, color=SLATE, style="italic",
    )
    tmp_book = SRC_DIR / "_tmp_st_book.png"
    fig2.savefig(tmp_book, dpi=150, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig2)
    im_book = Image.open(tmp_book).convert("RGB")
    save_pil_jpg(im_book, "11-style-transfer-lindau-book.jpg", quality=88)
    tmp_book.unlink(missing_ok=True)


def main() -> None:
    print("[VL11 Figures] Generating Matplotlib figures & Nano-Banana assets ...")
    fig1_halluzination_paradoxon()
    fig2_grounding_vergleich()
    fig3_diffusion_2d()
    fig4_noise_schedule_und_bild()
    fig5_style_transfer_lindau()
    build_nano_banana_assets()
    print("[VL11 Figures] Done.")


if __name__ == "__main__":
    main()
