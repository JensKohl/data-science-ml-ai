#!/usr/bin/env python3
"""Reproduzierbares Grafik-Skript für Vorlesung 08 /
Reproducible figure script for Lecture 08 (DE & EN)
(Computer Vision: CNNs, Data Augmentation & Transfer Learning with PyTorch).

Generates all 7 concept and real-data figures for Chapter 08:
1. 08-bild-als-rgb-tensor.png (4-stage strip: Color photo -> 6x6 zoom -> RGB channels -> normalized histogram)
2. 08-bild-invarianz-und-sobel.png (Original Labrador photos + real PyTorch Conv2d Sobel edge filters X & Y)
3. 08-malaria-zellraster-original.png (Real NIH Malaria cell images: 4x Uninfected vs. 4x Parasitized with original size)
4. 08-data-augmentation-malaria.png (Useful training augmentations on real blood cell vs. harmful distortion)
5. 08-backbone-effizienz-landkarte.png (Official ImageNet backbones: Top-1 accuracy vs. M params & training cost)
6. 08-malaria-modellvergleich.png (Real PyTorch MPS benchmark on all 27,558 NIH cells with strict patient split + 2x2 confusion matrix)
7. 08-vit-patches-vergleich.png (Outlook Vision Transformer: 14x14 patch grid of 16x16 pixels on healthy vs. infected cell)

Usage:
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python assets/figures/src/08_generate_figures.py --lang de
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python assets/figures/src/08_generate_figures.py --lang en
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python assets/figures/src/08_generate_figures.py --lang all
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image, ImageEnhance
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / "assets" / "figures"
EXTRACTED = ROOT / "research" / "extracted" / "vl08"
SAMPLES_DIR = EXTRACTED / "nih_samples"
MEDIA_V08 = EXTRACTED / "media" / "v08"
BENCH_JSON = EXTRACTED / "malaria_benchmark_results.json"

FIG_DIR.mkdir(parents=True, exist_ok=True)

BG_OUTER = "#14171c"
BG_PANEL = "#1b2028"
GRID_COL = "#28303c"
TEXT_MAIN = "#f0f3f6"
TEXT_MUTED = "#aeb6c0"
C_BLUE = "#4fa3c7"
C_TEAL = "#5fb49c"
C_AMBER = "#e0a952"
C_WARN = "#d96b5c"
C_SLATE = "#7b8a9a"


def out_dir_for(lang: str) -> Path:
    d = FIG_DIR / "en" if lang == "en" else FIG_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    ax.grid(True, color=GRID_COL, linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.2)


def fmt_dec(val: float, digits: int = 2, lang: str = "de") -> str:
    s = f"{val:.{digits}f}"
    return s.replace(".", ",") if lang == "de" else s


def fmt_pct(val: float, digits: int = 1, lang: str = "de") -> str:
    if lang == "de":
        return f"{val:.{digits}f} %".replace(".", ",")
    return f"{val:.{digits}f}%"


def fmt_int(val: int, lang: str = "de") -> str:
    s = f"{val:,d}"
    return s.replace(",", ".") if lang == "de" else s


LABELS = {
    "de": {
        "lab_panels": [
            ("1. Labrador Aufnahme A", "Blick nach links · anderes Gras"),
            ("2. Labrador Aufnahme B", "Andere Pose → Pixel verschoben!"),
            ("3. Conv2d: Vertikale Kanten", "Sobel X + ReLU (nur 9 Gewichte)"),
            ("4. Conv2d: Horizontale Kanten", "Sobel Y + ReLU (Rücken & Pfoten)"),
        ],
        "lab_sup": "Warum vollvernetzte MLPs an Bildern scheitern und wie lokale 3×3-Filter Strukturen unabhängig vom Ort erkennen",
        "grid_healthy": "Gesund (Uninfected)",
        "grid_infected": "Infiziert (Parasitized)",
        "grid_xlabel": "Original: {w}×{h} px · Ausstrich {pid}",
        "grid_sup": "Echte Mikroskop-Zellbilder: Verschiedene Größen, Formen & Parasiten-Positionen",
        "aug_items": [
            ("1. Original (Train)", "160×160 RGB · Infiziert"),
            ("2. Horizontal spiegeln", "Sinnvoll (Mikroskop-Lage egal)"),
            ("3. Drehung (+35°)", "Sinnvoll (Zelle frei drehbar)"),
            ("4. Helligkeit (+16 %)", "Sinnvoll (Lampen-Schwankung)"),
            ("5. Zu starker Zuschnitt!", "GEFAHR: Parasit weggeschnitten!"),
        ],
        "aug_sup": "Data Augmentation in PyTorch: Realitätsnahe Trainingsvarianten schützen vor Overfitting (NIEMALS auf Val/Test!)",
        "bb_unit_m": "Mio.",
        "bb_unit_w": "Gewichte",
        "bb_x1": "Gesamtanzahl Parameter (Millionen, kleiner = kompakter)",
        "bb_y1": "ImageNet-1K Top-1-Genauigkeit (%)",
        "bb_t1": "1. Genauigkeit vs. Parameterzahl bekannter Backbones",
        "bb_bars": [
            "VGG16 komplett\n(138,4 Mio.)",
            "ResNet50 komplett\n(25,6 Mio.)",
            "EfficientNet-B0\nPhase 2 Fine-Tuning",
            "MobileNetV2\nPhase 2 Fine-Tuning",
            "Eigenes CNN\n(3 Blöcke + GAP)",
            "MobileNetV2 Phase 1\n(nur neuer Kopf!)",
        ],
        "bb_x2": "Im Training anzupassende Gewichte (Millionen, log-Skala!)",
        "bb_t2": "2. Trainingsaufwand: Von Null vs. Transfer Learning",
        "bm_labels": {
            "mlp_pixels": "1. Vollvernetztes MLP\n(64×64 Pixel flach, 3,18 Mio.)",
            "mobilenetv2_wrong_norm": "2. MobileNetV2 Frozen\n(FALSCHE BGR-Skalierung!)",
            "mobilenetv2_frozen": "3. MobileNetV2 Phase 1\n(Eingefroren · 2.562 Gew.)",
            "efficientnet_b0_frozen": "4. EfficientNet-B0 Phase 1\n(Eingefroren · 2.562 Gew.)",
            "cnn_gap_aug": "5. Eigenes CNN (GAP + Aug.)\n(93.730 Gewichte)",
            "mobilenetv2_finetuned": "6. MobileNetV2 Phase 2\n(Fine-Tuning, lr = 1,5e-4)",
            "efficientnet_b0_finetuned": "7. EfficientNet-B0 Phase 2\n(Fine-Tuning, lr = 1,5e-4)",
        },
        "bm_leg_acc": "Test-Accuracy (Gesamt)",
        "bm_leg_rec": "Recall Infiziert (Sensitivität)",
        "bm_x1": "Leistung auf 30 völlig ungesehenen Test-Ausstrichen (%)",
        "bm_t1": "1. PyTorch-Benchmark auf NIH Malaria (strikter Patienten-Split)",
        "bm_cm_x": ["Vorhersage:\nGesund (0)", "Vorhersage:\nInfiziert (1)"],
        "bm_cm_y": ["Wahr:\nGesund (0)", "Wahr:\nInfiziert (1)"],
        "bm_cm_t": "2. Konfusionsmatrix ({best}, Phase 2)",
        "bm_cm_cells": [["TN (Korrekt gesund)", "FP (Fehlalarm)"], ["FN (Übersehen!)", "TP (Erkannt infiziert)"]],
        "vit_panels": [
            ("1. Gesunde Zelle in 14×14 = 196 Patches (je 16×16 px)", "Gleichmäßige Kacheln ohne lokalen Kontrastbruch"),
            ("2. Infizierte Zelle in 14×14 = 196 Patches (je 16×16 px)", "Wenige Kacheln tragen den violetten Parasiten → Self-Attention!"),
        ],
        "vit_sup": "Ausblick Vision Transformer (ViT): Bildkacheln als „Wörter“ statt gleitender 3×3-Faltungen",
        "rgb_t1": "1. Farbbild (128×128)",
        "rgb_x1": "49.152 Farbwerte",
        "rgb_t2": "2. Lupe: 6×6 Pixel (0..255)",
        "rgb_x2": "8-Bit-Werte (Grünkanal)",
        "rgb_t3": "3. PyTorch-Tensor (C=3, H, W)",
        "rgb_x3": "3 getrennte Helligkeitsgitter",
        "rgb_t4": "4. Normiert: (x/255 − μ) / σ",
        "rgb_x4": "Zentriert um 0 → stabile Gradienten",
    },
    "en": {
        "lab_panels": [
            ("1. Labrador Photo A", "Facing left · different grass"),
            ("2. Labrador Photo B", "Different pose → pixels shifted!"),
            ("3. Conv2d: Vertical Edges", "Sobel X + ReLU (only 9 weights)"),
            ("4. Conv2d: Horizontal Edges", "Sobel Y + ReLU (back & paws)"),
        ],
        "lab_sup": "Why Fully Connected MLPs Fail on Images and How Local 3×3 Filters Detect Patterns Anywhere",
        "grid_healthy": "Uninfected (Healthy)",
        "grid_infected": "Parasitized (Infected)",
        "grid_xlabel": "Original: {w}×{h} px · Smear {pid}",
        "grid_sup": "Real Microscope Cell Images: Varying Sizes, Shapes & Parasite Positions",
        "aug_items": [
            ("1. Original (Train)", "160×160 RGB · Parasitized"),
            ("2. Horizontal Flip", "Valid (orientation arbitrary)"),
            ("3. Rotation (+35°)", "Valid (cell rotates freely)"),
            ("4. Brightness (+16%)", "Valid (lamp variation)"),
            ("5. Excessive Crop!", "DANGER: Parasite cropped out!"),
        ],
        "aug_sup": "Data Augmentation in PyTorch: Realistic Training Variants Guard Against Overfitting (NEVER on Val/Test!)",
        "bb_unit_m": "M",
        "bb_unit_w": "weights",
        "bb_x1": "Total Parameters (millions, smaller = more compact)",
        "bb_y1": "ImageNet-1K Top-1 Accuracy (%)",
        "bb_t1": "1. Accuracy vs. Parameter Count of Pre-Trained Backbones",
        "bb_bars": [
            "VGG16 full\n(138.4M)",
            "ResNet50 full\n(25.6M)",
            "EfficientNet-B0\nPhase 2 Fine-Tuning",
            "MobileNetV2\nPhase 2 Fine-Tuning",
            "Custom CNN\n(3 Blocks + GAP)",
            "MobileNetV2 Phase 1\n(new head only!)",
        ],
        "bb_x2": "Weights Updated During Training (millions, log scale!)",
        "bb_t2": "2. Training Load: From Scratch vs. Transfer Learning",
        "bm_labels": {
            "mlp_pixels": "1. Fully Connected MLP\n(64×64 flat pixels, 3.18M)",
            "mobilenetv2_wrong_norm": "2. MobileNetV2 Frozen\n(WRONG BGR Scaling!)",
            "mobilenetv2_frozen": "3. MobileNetV2 Phase 1\n(Frozen · 2,562 weights)",
            "efficientnet_b0_frozen": "4. EfficientNet-B0 Phase 1\n(Frozen · 2,562 weights)",
            "cnn_gap_aug": "5. Custom CNN (GAP + Aug.)\n(93,730 weights)",
            "mobilenetv2_finetuned": "6. MobileNetV2 Phase 2\n(Fine-Tuning, lr = 1.5e-4)",
            "efficientnet_b0_finetuned": "7. EfficientNet-B0 Phase 2\n(Fine-Tuning, lr = 1.5e-4)",
        },
        "bm_leg_acc": "Test Accuracy (Overall)",
        "bm_leg_rec": "Recall Infected (Sensitivity)",
        "bm_x1": "Performance on 30 Completely Unseen Test Smears (%)",
        "bm_t1": "1. PyTorch Benchmark on NIH Malaria (Strict Patient Split)",
        "bm_cm_x": ["Predicted:\nUninfected (0)", "Predicted:\nParasitized (1)"],
        "bm_cm_y": ["True:\nUninfected (0)", "True:\nParasitized (1)"],
        "bm_cm_t": "2. Confusion Matrix ({best}, Phase 2)",
        "bm_cm_cells": [["TN (Correctly healthy)", "FP (False alarm)"], ["FN (Missed!)", "TP (Detected infected)"]],
        "vit_panels": [
            ("1. Uninfected Cell in 14×14 = 196 Patches (16×16 px ea.)", "Uniform patches with no local contrast break"),
            ("2. Parasitized Cell in 14×14 = 196 Patches (16×16 px ea.)", "A few patches carry the purple parasite → Self-Attention!"),
        ],
        "vit_sup": "Outlook Vision Transformer (ViT): Image Patches as \"Words\" Instead of Sliding 3×3 Convolutions",
        "rgb_t1": "1. Color Image (128×128)",
        "rgb_x1": "49,152 color values",
        "rgb_t2": "2. Zoom: 6×6 Pixels (0..255)",
        "rgb_x2": "8-bit values (green channel)",
        "rgb_t3": "3. PyTorch Tensor (C=3, H, W)",
        "rgb_x3": "3 separate brightness grids",
        "rgb_t4": "4. Normalized: (x/255 − μ) / σ",
        "rgb_x4": "Centered at 0 → stable gradients",
    },
}


# ---------------------------------------------------------------------------
# 1. Labrador-Invarianz & echte PyTorch-Sobel-Kantenfilterung
# ---------------------------------------------------------------------------
def build_labrador_sobel_figure(langs: list[str]) -> None:
    dog_a = Image.open(MEDIA_V08 / "image18.jpeg").convert("RGB")
    dog_b = Image.open(MEDIA_V08 / "image19.jpeg").convert("RGB")

    def center_sq(im: Image.Image, sz: int = 224) -> np.ndarray:
        w, h = im.size
        s = min(w, h)
        l = (w - s) // 2
        t = (h - s) // 2
        return np.asarray(im.crop((l, t, l + s, t + s)).resize((sz, sz), Image.BILINEAR), dtype=np.float32) / 255.0

    arr_a = center_sq(dog_a, 224)
    arr_b = center_sq(dog_b, 224)
    gray_b = (0.299 * arr_b[:, :, 0] + 0.587 * arr_b[:, :, 1] + 0.114 * arr_b[:, :, 2]).astype(np.float32)

    sobel_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32).view(1, 1, 3, 3)
    sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)

    with torch.no_grad():
        x_in = torch.from_numpy(gray_b).view(1, 1, 224, 224)
        fx = torch.relu(nn.functional.conv2d(x_in, sobel_x, padding=1)).squeeze().numpy()
        fy = torch.relu(nn.functional.conv2d(x_in, sobel_y, padding=1)).squeeze().numpy()

    for lang in langs:
        L = LABELS[lang]
        fig, axes = plt.subplots(1, 4, figsize=(12.8, 3.95), dpi=160)
        fig.patch.set_facecolor(BG_OUTER)

        panels = [
            (arr_a, None, L["lab_panels"][0][0], L["lab_panels"][0][1], TEXT_MAIN),
            (arr_b, None, L["lab_panels"][1][0], L["lab_panels"][1][1], C_AMBER),
            (fx, "viridis", L["lab_panels"][2][0], L["lab_panels"][2][1], C_BLUE),
            (fy, "viridis", L["lab_panels"][3][0], L["lab_panels"][3][1], C_TEAL),
        ]
        for ax, (im_arr, cmap, title, sub, col) in zip(axes, panels):
            ax.set_facecolor(BG_PANEL)
            if cmap is None:
                ax.imshow(im_arr)
            else:
                vmax = float(np.percentile(im_arr, 98.5)) or 1.0
                ax.imshow(im_arr, cmap=cmap, vmin=0.0, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color("#334050")
                sp.set_linewidth(1.2)
            ax.set_title(title, color=col, fontsize=10.3, fontweight="bold", pad=7)
            ax.set_xlabel(sub, color=TEXT_MUTED, fontsize=8.9, labelpad=6)

        fig.suptitle(L["lab_sup"], color=TEXT_MAIN, fontsize=11.4, fontweight="bold", y=0.97)
        plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.92])
        fig.savefig(out_dir_for(lang) / "08-bild-invarianz-und-sobel.png", facecolor=BG_OUTER)
        plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Echte NIH-Malaria-Zellen (4 Gesund vs. 4 Infiziert mit Originalgröße)
# ---------------------------------------------------------------------------
def build_malaria_grid_figure(langs: list[str]) -> None:
    nih_root = Path("/tmp/nih_malaria/cell_images")
    all_h = sorted((nih_root / "Uninfected").glob("*.png")) if (nih_root / "Uninfected").exists() else []
    all_i = sorted((nih_root / "Parasitized").glob("*.png")) if (nih_root / "Parasitized").exists() else []
    if len(all_h) > 11900 and len(all_i) > 12100:
        hlt_files = [all_h[120], all_h[3400], all_h[7800], all_h[11900]]
        inf_files = [all_i[250], all_i[4100], all_i[8300], all_i[12100]]
    else:
        hlt_files = sorted(SAMPLES_DIR.glob("healthy_*.png"))[:4]
        inf_files = sorted(SAMPLES_DIR.glob("infected_*.png"))[:4]

    for lang in langs:
        L = LABELS[lang]
        fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.45), dpi=160)
        fig.patch.set_facecolor(BG_OUTER)

        for col_idx in range(4):
            for row_idx, (p, tag, col) in enumerate([
                (hlt_files[col_idx], L["grid_healthy"], C_TEAL),
                (inf_files[col_idx], L["grid_infected"], C_AMBER),
            ]):
                ax = axes[row_idx, col_idx]
                im = Image.open(p).convert("RGB")
                w, h = im.size
                stem = p.stem
                pid = stem.split("Thin")[0].split("thin")[0].split("_")[0].upper()
                ax.set_facecolor("#0d1014")
                ax.imshow(im)
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color(col)
                    sp.set_linewidth(1.5)
                ax.set_title(f"{tag}", color=col, fontsize=9.8, fontweight="bold", pad=5)
                ax.set_xlabel(L["grid_xlabel"].format(w=w, h=h, pid=pid), color=TEXT_MUTED, fontsize=8.4, labelpad=4)

        fig.suptitle(L["grid_sup"], color=TEXT_MAIN, fontsize=11.3, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
        fig.savefig(out_dir_for(lang) / "08-malaria-zellraster-original.png", facecolor=BG_OUTER)
        plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Data Augmentation auf echter Malaria-Zelle (sinnvoll vs. schädlich)
# ---------------------------------------------------------------------------
def build_augmentation_figure(langs: list[str]) -> None:
    p = sorted(SAMPLES_DIR.glob("infected_*.png"))[0]
    orig = Image.open(p).convert("RGB").resize((160, 160), Image.BILINEAR)

    flip_h = orig.transpose(Image.FLIP_LEFT_RIGHT)
    rot_35 = orig.rotate(35, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
    bright = ImageEnhance.Brightness(orig).enhance(1.16)
    # Harmful example: extreme crop into healthy right half of cell (parasite on left edge is completely cut off!)
    bad_crop = orig.crop((62, 34, 152, 124)).resize((160, 160), Image.BILINEAR)
    bad_arr = np.asarray(bad_crop, dtype=np.float32) / 255.0
    # Strip purple/pink color contrast to illustrate destructive color distortion alongside bad cropping
    bad_arr = np.stack([bad_arr[:, :, 1], bad_arr[:, :, 1], bad_arr[:, :, 1]], axis=-1)

    arrs = [np.asarray(orig), np.asarray(flip_h), np.asarray(rot_35), np.asarray(bright), bad_arr]
    cols = [C_BLUE, C_TEAL, C_TEAL, C_TEAL, C_WARN]

    for lang in langs:
        L = LABELS[lang]
        fig, axes = plt.subplots(1, 5, figsize=(12.8, 3.45), dpi=160)
        fig.patch.set_facecolor(BG_OUTER)

        for ax, arr, (title, sub), col in zip(axes, arrs, L["aug_items"], cols):
            ax.set_facecolor("#0d1014")
            ax.imshow(arr)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(col)
                sp.set_linewidth(1.8 if col == C_WARN else 1.3)
            ax.set_title(title, color=col, fontsize=9.8, fontweight="bold", pad=6)
            ax.set_xlabel(sub, color=TEXT_MUTED if col != C_WARN else C_WARN, fontsize=8.4, labelpad=5)

        fig.suptitle(L["aug_sup"], color=TEXT_MAIN, fontsize=11.1, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.91])
        fig.savefig(out_dir_for(lang) / "08-data-augmentation-malaria.png", facecolor=BG_OUTER)
        plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Vortrainierte ImageNet-Backbones im Effizienz-Vergleich
# ---------------------------------------------------------------------------
def build_backbone_map_figure(langs: list[str]) -> None:
    # Official torchvision ImageNet-1K V1 weights specifications
    models_spec = [
        ("AlexNet (2012)", 61.1, 56.52, C_SLATE, (12, -6)),
        ("VGG16 (2015)", 138.4, 71.59, "#8d7bb8", (-118, -10)),
        ("ResNet50 (2016)", 25.6, 76.13, C_BLUE, (11, -11)),
        ("MobileNetV2 (2018)", 3.5, 71.88, C_TEAL, (10, -10)),
        ("EfficientNet-B0 (2019)", 5.3, 77.69, C_TEAL, (10, 6)),
        ("ViT-B/16 (2021)", 86.6, 81.07, C_AMBER, (14, -6)),
    ]
    bars_vals = [138.36, 25.56, 3.16, 1.68, 0.093730, 0.002562]
    bars_cols = ["#8d7bb8", C_SLATE, C_AMBER, C_BLUE, C_TEAL, C_TEAL]

    for lang in langs:
        L = LABELS[lang]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.35), dpi=160)
        fig.patch.set_facecolor(BG_OUTER)
        style_ax(ax1)
        style_ax(ax2)

        for name, params_m, top1, col, (dx, dy) in models_spec:
            sz = 80 + params_m * 2.8
            ax1.scatter(params_m, top1, s=sz, color=col, alpha=0.88, edgecolors="#ffffff", linewidth=1.3, zorder=4)
            p_txt = f"{fmt_dec(params_m, 1, lang)} {L['bb_unit_m']}" if lang == "de" else f"{fmt_dec(params_m, 1, lang)}{L['bb_unit_m']}"
            ax1.annotate(
                f"{name}\n({p_txt} · {fmt_pct(top1, 1, lang)})",
                xy=(params_m, top1), xytext=(dx, dy), textcoords="offset points",
                color=TEXT_MAIN, fontsize=8.3, fontweight="bold",
            )

        ax1.set_xlim(-6, 156)
        ax1.set_ylim(53, 84.5)
        ax1.set_xlabel(L["bb_x1"], color=TEXT_MAIN, fontsize=9.6)
        ax1.set_ylabel(L["bb_y1"], color=TEXT_MAIN, fontsize=9.6)
        ax1.set_title(L["bb_t1"], color=TEXT_MAIN, fontsize=10.5, fontweight="bold", pad=8)

        bars_labels = L["bb_bars"]
        y_pos = np.arange(len(bars_labels))
        ax2.barh(y_pos, bars_vals, color=bars_cols, edgecolor="#ffffff", linewidth=0.8, height=0.58)
        ax2.set_xscale("log")
        ax2.set_xlim(0.001, 450)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(bars_labels, color=TEXT_MAIN, fontsize=8.7)
        ax2.invert_yaxis()
        ax2.set_xlabel(L["bb_x2"], color=TEXT_MAIN, fontsize=9.6)
        ax2.set_title(L["bb_t2"], color=TEXT_MAIN, fontsize=10.5, fontweight="bold", pad=8)

        for idx, v in enumerate(bars_vals):
            if v < 0.2:
                txt = f"{fmt_int(int(round(v * 1e6)), lang)} {L['bb_unit_w']}"
            else:
                txt = f"{fmt_dec(v, 2, lang)} {L['bb_unit_m']}" if lang == "de" else f"{fmt_dec(v, 2, lang)}{L['bb_unit_m']}"
            ax2.text(v * 1.22, idx, txt, va="center", color=TEXT_MAIN, fontsize=8.5, fontweight="bold")

        plt.tight_layout()
        fig.savefig(out_dir_for(lang) / "08-backbone-effizienz-landkarte.png", facecolor=BG_OUTER)
        plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Echter PyTorch-Malaria-Modellvergleich + Konfusionsmatrix (Patienten-Split)
# ---------------------------------------------------------------------------
def build_malaria_benchmark_figure(langs: list[str]) -> None:
    data = json.loads(BENCH_JSON.read_text())
    m = data["models"]

    order_keys = [
        ("mlp_pixels", C_SLATE),
        ("mobilenetv2_wrong_norm", "#8d7bb8"),
        ("mobilenetv2_frozen", C_AMBER),
        ("efficientnet_b0_frozen", C_AMBER),
        ("cnn_gap_aug", C_BLUE),
        ("mobilenetv2_finetuned", C_TEAL),
        ("efficientnet_b0_finetuned", C_TEAL),
    ]
    accs = [m[k]["test"]["accuracy"] * 100 for k, _ in order_keys]
    recs = [m[k]["test"]["recall_infected"] * 100 for k, _ in order_keys]
    cols = [c for _, c in order_keys]

    best_key = (
        "efficientnet_b0_finetuned"
        if m["efficientnet_b0_finetuned"]["test"]["accuracy"] >= m["mobilenetv2_finetuned"]["test"]["accuracy"]
        else "mobilenetv2_finetuned"
    )
    best_title = "EfficientNet-B0" if best_key == "efficientnet_b0_finetuned" else "MobileNetV2"
    cm = np.array(m[best_key]["test"]["confusion_matrix"])
    cmap_cm = LinearSegmentedColormap.from_list("petrol_cm", ["#1b2028", "#234b5e", "#3b87a8", "#5fb49c"])

    for lang in langs:
        L = LABELS[lang]
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(13.1, 4.75), dpi=160, gridspec_kw={"width_ratios": [1.48, 1.0]}
        )
        fig.patch.set_facecolor(BG_OUTER)
        style_ax(ax1)

        y_pos = np.arange(len(order_keys))
        labels = [L["bm_labels"][k] for k, _ in order_keys]

        ax1.barh(y_pos - 0.17, accs, height=0.33, color=cols, edgecolor="#ffffff", linewidth=0.7, label=L["bm_leg_acc"])
        ax1.barh(y_pos + 0.17, recs, height=0.33, color=cols, alpha=0.52, edgecolor="#ffffff", linewidth=0.7, hatch="//", label=L["bm_leg_rec"])

        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(labels, color=TEXT_MAIN, fontsize=8.3)
        ax1.invert_yaxis()
        ax1.set_xlim(50, 117.5)
        ax1.set_xlabel(L["bm_x1"], color=TEXT_MAIN, fontsize=9.3)
        ax1.set_title(L["bm_t1"], color=TEXT_MAIN, fontsize=10.2, fontweight="bold", pad=8)

        for idx, (a, r) in enumerate(zip(accs, recs)):
            ax1.text(
                max(a, r) + 0.7, idx,
                f"Acc {fmt_pct(a, 1, lang)} | Rec {fmt_pct(r, 1, lang)}",
                va="center", color=TEXT_MAIN, fontsize=7.8, fontweight="bold"
            )

        leg = ax1.legend(loc="upper right", frameon=True, fontsize=8.0)
        leg.get_frame().set_facecolor("#12161c")
        leg.get_frame().set_edgecolor("#334050")
        for t in leg.get_texts():
            t.set_color(TEXT_MAIN)

        ax2.set_facecolor(BG_PANEL)
        ax2.imshow(cm, cmap=cmap_cm)
        ax2.set_xticks([0, 1])
        ax2.set_yticks([0, 1])
        ax2.set_xticklabels(L["bm_cm_x"], color=TEXT_MAIN, fontsize=8.8, fontweight="bold")
        ax2.set_yticklabels(L["bm_cm_y"], color=TEXT_MAIN, fontsize=8.8, fontweight="bold")
        ax2.set_title(L["bm_cm_t"].format(best=best_title), color=TEXT_MAIN, fontsize=10.1, fontweight="bold", pad=8)

        cell_names = L["bm_cm_cells"]
        for r_i in range(2):
            for c_i in range(2):
                val = int(cm[r_i, c_i])
                row_pct = 100.0 * val / max(1, cm[r_i].sum())
                is_fn = (r_i == 1 and c_i == 0)
                tcol = "#f3c978" if is_fn else "#ffffff"
                ax2.text(
                    c_i, r_i,
                    f"{fmt_int(val, lang)}\n({fmt_pct(row_pct, 1, lang)})\n{cell_names[r_i][c_i]}",
                    ha="center", va="center", color=tcol, fontsize=9.1, fontweight="bold"
                )
        for sp in ax2.spines.values():
            sp.set_color(GRID_COL)

        plt.tight_layout()
        fig.savefig(out_dir_for(lang) / "08-malaria-modellvergleich.png", facecolor=BG_OUTER)
        plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Ausblick Vision Transformer (ViT): 14×14 Patches à 16×16 Pixel
# ---------------------------------------------------------------------------
def build_vit_patches_figure(langs: list[str]) -> None:
    hlt_p = sorted(SAMPLES_DIR.glob("healthy_*.png"))[0]
    inf_p = sorted(SAMPLES_DIR.glob("infected_*.png"))[0]
    im_h = np.asarray(Image.open(hlt_p).convert("RGB").resize((224, 224), Image.BILINEAR))
    im_i = np.asarray(Image.open(inf_p).convert("RGB").resize((224, 224), Image.BILINEAR))

    def make_patch_canvas(arr: np.ndarray, patch: int = 16, gap: int = 2) -> np.ndarray:
        n_p = 224 // patch  # 14
        out_sz = n_p * patch + (n_p - 1) * gap
        canvas = np.full((out_sz, out_sz, 3), 240, dtype=np.uint8)
        for r in range(n_p):
            for c in range(n_p):
                y0 = r * (patch + gap)
                x0 = c * (patch + gap)
                canvas[y0:y0 + patch, x0:x0 + patch] = arr[r * patch:(r + 1) * patch, c * patch:(c + 1) * patch]
        return canvas

    c_h = make_patch_canvas(im_h)
    c_i = make_patch_canvas(im_i)

    for lang in langs:
        L = LABELS[lang]
        fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.75), dpi=160)
        fig.patch.set_facecolor(BG_OUTER)

        for ax, arr, (title, sub), col in [
            (axes[0], c_h, L["vit_panels"][0], C_TEAL),
            (axes[1], c_i, L["vit_panels"][1], C_AMBER),
        ]:
            ax.set_facecolor(BG_PANEL)
            ax.imshow(arr)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(col)
                sp.set_linewidth(1.6)
            ax.set_title(title, color=col, fontsize=10.2, fontweight="bold", pad=7)
            ax.set_xlabel(sub, color=TEXT_MUTED, fontsize=9.0, labelpad=6)

        fig.suptitle(L["vit_sup"], color=TEXT_MAIN, fontsize=11.2, fontweight="bold", y=0.98)
        plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.92])
        fig.savefig(out_dir_for(lang) / "08-vit-patches-vergleich.png", facecolor=BG_OUTER)
        plt.close(fig)


def build_rgb_tensor_strip_figure(langs: list[str]) -> None:
    """Compact 4-stage visual strip for Slide 5/6: Photo -> 6x6 Pixel Numbers -> R, G, B Channels -> Normalized."""
    inf_p = sorted(SAMPLES_DIR.glob("infected_*.png"))[0]
    im_rgb = np.asarray(Image.open(inf_p).convert("RGB").resize((128, 128), Image.BILINEAR), dtype=np.uint8)

    # Find parasite dark/purple hotspot for 6x6 zoom patch
    green_ch = im_rgb[:, :, 1].astype(np.float32)
    red_ch = im_rgb[:, :, 0].astype(np.float32)
    mask_score = (red_ch - green_ch) + (200.0 - green_ch) * 0.5
    mask_score[:20, :] = -999
    mask_score[-20:, :] = -999
    mask_score[:, :20] = -999
    mask_score[:, -20:] = -999
    cy, cx = np.unravel_index(int(np.argmax(mask_score)), mask_score.shape)
    y0, x0 = max(0, cy - 3), max(0, cx - 3)
    patch6 = im_rgb[y0:y0 + 6, x0:x0 + 6, :]

    small = np.asarray(Image.fromarray(im_rgb).resize((64, 64), Image.BILINEAR), dtype=np.float32) / 255.0
    gap = np.full((64, 4, 3), 0.11, dtype=np.float32)
    r_vis = np.stack([small[:, :, 0], small[:, :, 0] * 0.22, small[:, :, 0] * 0.22], axis=-1)
    g_vis = np.stack([small[:, :, 1] * 0.22, small[:, :, 1], small[:, :, 1] * 0.22], axis=-1)
    b_vis = np.stack([small[:, :, 2] * 0.25, small[:, :, 2] * 0.35, small[:, :, 2]], axis=-1)
    strip_rgb = np.clip(np.concatenate([r_vis, gap, g_vis, gap, b_vis], axis=1), 0, 1)
    norm_vals = ((im_rgb.astype(np.float32) / 255.0) - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    bins = np.linspace(-2.4, 2.4, 34)

    for lang in langs:
        L = LABELS[lang]
        fig, axes = plt.subplots(
            1, 4, figsize=(12.6, 2.55), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.08, 1.38, 1.2]}
        )
        fig.patch.set_facecolor(BG_OUTER)

        # Panel 1: Original RGB cell with zoom box
        ax = axes[0]
        ax.set_facecolor(BG_PANEL)
        ax.imshow(im_rgb)
        rect = plt.Rectangle((x0 - 0.5, y0 - 0.5), 6, 6, fill=False, edgecolor=C_AMBER, linewidth=2.0)
        ax.add_patch(rect)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(C_BLUE)
        ax.set_title(L["rgb_t1"], color=TEXT_MAIN, fontsize=9.4, fontweight="bold", pad=5)
        ax.set_xlabel(L["rgb_x1"], color=TEXT_MUTED, fontsize=8.3, labelpad=4)

        # Panel 2: 6x6 zoomed pixel values (Green channel 0..255, tinted green to match Panel 3's G channel)
        ax = axes[1]
        ax.set_facecolor(BG_PANEL)
        g_patch = patch6[:, :, 1].astype(np.float32) / 255.0
        g_patch_vis = np.clip(np.stack([g_patch * 0.22, g_patch, g_patch * 0.22], axis=-1), 0, 1)
        ax.imshow(g_patch_vis)
        for r in range(6):
            for c in range(6):
                val = int(patch6[r, c, 1])
                lum = (
                    0.299 * g_patch_vis[r, c, 0]
                    + 0.587 * g_patch_vis[r, c, 1]
                    + 0.114 * g_patch_vis[r, c, 2]
                ) * 255.0
                tc = "#11151c" if lum > 138 else "#ffffff"
                ax.text(c, r, str(val), ha="center", va="center", fontsize=7.2, fontweight="bold", color=tc)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(C_AMBER)
        ax.set_title(L["rgb_t2"], color=C_AMBER, fontsize=9.4, fontweight="bold", pad=5)
        ax.set_xlabel(L["rgb_x2"], color=TEXT_MUTED, fontsize=8.3, labelpad=4)

        # Panel 3: 3 stacked RGB channel maps side by side
        ax = axes[2]
        ax.set_facecolor(BG_PANEL)
        ax.imshow(strip_rgb)
        ax.text(32, 57, "R", ha="center", va="center", color="#ffffff", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#12161ccc", edgecolor="none"))
        ax.text(32 + 68, 57, "G", ha="center", va="center", color="#ffffff", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#12161ccc", edgecolor="none"))
        ax.text(32 + 136, 57, "B", ha="center", va="center", color="#ffffff", fontsize=8.5, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#12161ccc", edgecolor="none"))
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID_COL)
        ax.set_title(L["rgb_t3"], color=TEXT_MAIN, fontsize=9.4, fontweight="bold", pad=5)
        ax.set_xlabel(L["rgb_x3"], color=TEXT_MUTED, fontsize=8.3, labelpad=4)

        # Panel 4: Normalized distribution around 0
        ax = axes[3]
        style_ax(ax)
        ax.hist(norm_vals[:, :, 0].ravel(), bins=bins, alpha=0.55, color="#d49a45", label="R", density=True)
        ax.hist(norm_vals[:, :, 1].ravel(), bins=bins, alpha=0.55, color=C_TEAL, label="G", density=True)
        ax.hist(norm_vals[:, :, 2].ravel(), bins=bins, alpha=0.55, color=C_BLUE, label="B", density=True)
        ax.axvline(0.0, color="#ffffff", linestyle="--", linewidth=1.1)
        ax.set_xlim(-2.4, 2.4)
        ax.set_yticks([])
        ax.tick_params(axis="x", labelsize=8.0)
        ax.set_title(L["rgb_t4"], color=C_TEAL, fontsize=9.4, fontweight="bold", pad=5)
        ax.set_xlabel(L["rgb_x4"], color=TEXT_MUTED, fontsize=8.3, labelpad=4)
        ax.legend(loc="upper left", frameon=False, fontsize=7.5, handlelength=1.0, labelcolor=TEXT_MAIN)

        plt.tight_layout(pad=0.65)
        fig.savefig(out_dir_for(lang) / "08-bild-als-rgb-tensor.png", facecolor=BG_OUTER)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lecture 08 figures (DE/EN).")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]

    build_rgb_tensor_strip_figure(langs)
    build_labrador_sobel_figure(langs)
    build_malaria_grid_figure(langs)
    build_augmentation_figure(langs)
    build_backbone_map_figure(langs)
    build_malaria_benchmark_figure(langs)
    build_vit_patches_figure(langs)
    print(f"Generated all 7 figures for Lecture 08 ({', '.join(langs)}) successfully.")


if __name__ == "__main__":
    main()
