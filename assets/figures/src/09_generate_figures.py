#!/usr/bin/env python3
"""Reproduzierbares Grafik-Skript fuer Vorlesung 09 /
Reproducible figure script for Lecture 09 (DE & EN)
(Explainable AI, Bias, Fairness & AI Regulation / EU AI Act).

Erzeugt alle 8 Echtdaten- und Konzept-Grafiken fuer Kapitel 09 im einheitlichen Dark-Theme
(ohne Quellenangaben direkt im Bild; Quellen stehen in den Bildunterschriften):
1. 09-rudin-check-spektrum.png (2-Panel Rudin-Check: Tabellen German Credit vs. Rohbilder NIH Malaria VL 08)
2. 09-permutation-vs-gini.png (Baum-Gini-Falle auf Train vs. Permutation Feature Importance auf Test)
3. 09-lime-vs-shap-mechanik.png (LIME lokale Tangente vs. echter TreeSHAP-Waterfall 21jaehriger Berufsanfaenger)
4. 09-shap-beeswarm-german-credit.png (Globale TreeSHAP-Auswertung auf UCI German Credit: Mean |SHAP| + Beeswarm)
5. 09-malaria-featuremaps-sanity.png (Fruehe 112x112 vs. tiefe 7x7 Feature Maps + Adebayo Sanity-Check)
6. 09-malaria-gradcam-vergleich.png (PyTorch Grad-CAM auf MobileNetV2 224x224: Phase 1 vs. Phase 2 Fine-Tuning)
7. 09-vit-attention-heads.png (ViT-Tiny aus VL 08: 3 Attention-Heads Block 12 + 12-Block-Rollout auf derselben Zelle)
8. 09-fairness-proxy-audit.png (Fairness- & Proxy-Audit auf UCI German Credit: Unawareness, Proxys, Unmoeglichkeitssatz)

Usage:
  uv run python assets/figures/src/09_generate_figures.py --lang de
  uv run python assets/figures/src/09_generate_figures.py --lang en
  uv run python assets/figures/src/09_generate_figures.py --lang all
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_moons
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / "assets" / "figures"
DATA_GC = ROOT / "datasets" / "german_credit.csv"
CACHE_GCAM = ROOT / "research" / "extracted" / "vl09" / "gradcam_malaria_cache.npz"
BENCH_GCAM = ROOT / "research" / "extracted" / "vl09" / "gradcam_benchmark.json"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["axes.unicode_minus"] = True

BG_OUTER = "#14171c"
BG_PANEL = "#1b2028"
GRID_COL = "#28303c"
TEXT_MAIN = "#f0f3f6"
TEXT_MUTED = "#aeb6c0"
C_BLUE = "#4fa3c7"
C_TEAL = "#5fb49c"
C_AMBER = "#e0a952"
C_PURPLE = "#8d7bb8"
C_WARN = "#d96b5c"

FEAT_LABELS = {
    "de": {
        "checking_status": "Girokonto-Saldo",
        "duration_months": "Kreditlaufzeit (Mon.)",
        "credit_amount": "Kredithöhe (DM)",
        "savings_status": "Sparguthaben",
        "purpose": "Verwendungszweck",
        "credit_history": "Kredithistorie",
        "age_years": "Alter (Jahre)",
        "employment_duration": "Beschäftigungsdauer",
        "housing": "Wohnstatus",
        "property": "Vermögen / Sicherheiten",
        "installment_rate_pct": "Ratenquote (% Eink.)",
        "other_installment_plans": "Weitere Ratenkäufe",
        "residence_years": "Wohnhaft seit (J.)",
        "other_debtors": "Bürgen / Mitantragst.",
        "job_qualification": "Berufsqualifikation",
        "existing_credits": "Laufende Kredite",
        "telephone": "Telefonanschluß",
        "dependents": "Unterhaltspflichtige",
        "zufalls_antrags_nr": "Zufällige Antrags-ID!",
    },
    "en": {
        "checking_status": "Checking Account Balance",
        "duration_months": "Loan Duration (mo.)",
        "credit_amount": "Credit Amount (DM)",
        "savings_status": "Savings Balance",
        "purpose": "Loan Purpose",
        "credit_history": "Credit History",
        "age_years": "Age (years)",
        "employment_duration": "Employment Duration",
        "housing": "Housing Status",
        "property": "Property / Collateral",
        "installment_rate_pct": "Installment Rate (% inc.)",
        "other_installment_plans": "Other Installment Plans",
        "residence_years": "Residence Since (yrs)",
        "other_debtors": "Guarantors / Co-applicants",
        "job_qualification": "Job Qualification",
        "existing_credits": "Existing Credits",
        "telephone": "Telephone",
        "dependents": "Dependents",
        "zufalls_antrags_nr": "Random Application ID!",
    },
}

LABELS = {
    "de": {
        "tab_models": ["Baum\nTiefe 3", "Logistische\nRegression", "Gradient\nBoosting", "Random\nForest"],
        "tab_ylabel": "Test-ROC-AUC (%)",
        "tab_title": "1. Strukturierte Tabelle: UCI German Credit",
        "tab_leg_gb": "Glass-Box (intrinsisch interpretierbar)",
        "tab_leg_bb": "Black-Box (Baum-Ensemble)",
        "tab_note": "Abstand Glass-Box zu Ensemble nur 2,3 bis 3,4 %-Punkte",
        "vis_models": ["Baum\nTiefe 3", "Logist.\nReg.", "Pixel-\nMLP", "Compact\nCNN", "MobileNet\nV2 (Ph. 2)", "ViT-Tiny\n(VL 08)"],
        "vis_ylabel": "Patienten-Test-Accuracy (%)",
        "vis_title": "2. Unstrukturierte Rohbilder: NIH Malaria (VL 08, n = 3.585)",
        "vis_leg_gb": "Glass-Box auf Rohpixeln",
        "vis_leg_mlp": "Vollvernetztes Pixel-MLP",
        "vis_leg_cnn": "Tiefe Bildnetze (CNN & ViT)",
        "vis_note": "Rohbilder: Tiefe Netze schlagen Glass-Box um über 30 %-Punkte → Post-hoc-XAI nötig",
        "perm_xlabel": "Relativer Wichtigkeitsanteil (%)",
        "perm_title": "Baum-Gini (Train) vs. Permutation Importance (Test)",
        "perm_leg_gini": "Baum-Gini-Importance (Trainings-Splits)",
        "perm_leg_trap": "Gini-Falle: wertlose Zufalls-ID (8,0 %!)",
        "perm_leg_perm": "Permutation Importance (Testset)",
        "lime_a": "LIME-Gerade A (enger Radius σ = 0,19)",
        "lime_b": "LIME-Gerade B (weiter Radius σ = 0,58)",
        "lime_star": "Erklärter Einzelfall x*",
        "lime_x1": "Merkmal $x_1$",
        "lime_x2": "Merkmal $x_2$",
        "lime_title": "1. LIME: Lokale Störung & lineare Tangente",
        "wf_age": "Alter = {age} J.",
        "wf_chk": "Girokonto < 0 DM",
        "wf_hist": "Historie: andere Kredite pünktl.",
        "wf_house": "Wohnstatus = Miete",
        "wf_sav": "Sparguthaben < 100 DM",
        "wf_dur": "Laufzeit = {dur} Mon.",
        "wf_amt": "Summe = {amt} DM",
        "wf_rest": "Übrige 12 Merkmale",
        "wf_xlabel": "Vorhergesagtes Ausfallrisiko f(x) in % (Schwelle 50 % gestrichelt)",
        "wf_title": "2. TreeSHAP-Waterfall: 21jähriger Berufsanfänger",
        "wf_base": "Basis E[f(X)] = {val}",
        "wf_end": "Endwert f(x) = {val} → Abgelehnt",
        "bee_xlabel1": "Mittlerer absoluter Beitrag mean(|SHAP|) in %-Pkt.",
        "bee_title1": "1. Globale Stärke: Wie stark bewegt jedes Merkmal f(x)?",
        "bee_xlabel2": "SHAP-Wert in %-Punkten (< 0 senkt Risiko | > 0 erhöht Ausfallrisiko)",
        "bee_title2": "2. Globale Richtung (Beeswarm über alle 250 Testanträge)",
        "bee_cbar": ["Niedrig /\nKat. A", "Hoch /\nKat. B"],
        "fm_t1": "1. Eingabebild (224×224)\nVioletter Parasit sichtbar",
        "fm_t2": "2. Frühe Feature Map ({h}×{w})\nScharfe Zellkontur & Kante",
        "fm_t3": "3. Frühe Feature Map ({h}×{w})\nLokaler Farb-/Innenkontrast",
        "fm_t4": "4. Tiefe Feature Map ({h}×{w})\nAbstrakt & grob → unlesbar!",
        "fm_t5": "5. Pixel-Saliency (trainiert)\nStark verrauschte Einzelpixel",
        "fm_t6": "6. Guided Backprop (ZUFALLS-Netz!)\nZeigt trotzdem Zellrand (Falle!)",
        "fm_t7": "7. Grad-CAM (trainiert, Phase 2)\nTrifft exakt den Parasiten",
        "fm_t8": "8. Grad-CAM (ZUFALLS-Netz)\nVerliert Parasiten-Fokus (Sanity OK)",
        "fm_sup": "Warum wir Grad-CAM brauchen & der Zufallstest (Sanity-Check)",
        "gc_t1": "1. Originalzelle (NIH Test)\nVioletter Parasit rechts sichtbar",
        "gc_t2": "2. Phase 1: Backbone eingefroren\nVorhersage: {p} Infiziert\nBreiter Rand-Fokus ({foc})",
        "gc_t3": "3. Phase 2: Obere Blöcke aufgetaut\nVorhersage: {p} Infiziert\nPräziser Parasiten-Fokus ({foc}!)",
        "gc_cbar": ["0,0", "0,5", "1,0"],
        "gc_cats": ["Mini-Test-\nGenauigkeit", "Grad-CAM-Fokus\nauf Parasit"],
        "gc_p1": "Phase 1 (eingefroren)",
        "gc_p2": "Phase 2 (Fine-Tuning)",
        "gc_ylabel": "Wert in %",
        "gc_t4": "4. Accuracy vs. Erreger-Fokus:\n+{dacc} %-Pkt. Acc., Fokus {f1} → {f2}",
        "vit_t1": "1. Originalzelle (224×224)\nIdentisch zu Grad-CAM (Abb. 9)",
        "vit_t2": "2. ViT-Tiny · Head 1\nBlock 12 (14×14 Patches)",
        "vit_t3": "3. ViT-Tiny · Head 2\nBlock 12 (14×14 Patches)",
        "vit_t4": "4. ViT-Tiny · Head 3\nBlock 12 (14×14 Patches)",
        "vit_t5": "5. 12-Block Attention Rollout\nVorhersage: {p} Infiziert",
        "vit_sup": "ViT-Tiny (VL 08, 96,6 % Patienten-Test-Accuracy): 14×14 Multi-Head Self-Attention & 12-Block-Rollout",
        "fair_young": "Berufseinsteiger (≤ 25 J.)",
        "fair_est": "Etablierte (> 25 J.)",
        "fair_xticks": ["1. Mit Spalte\nAlter", "2. Spalte Alter\ngelöscht!"],
        "fair_ylabel1": "Fehlablehnung guter Zahler (FPR in %)",
        "fair_title1": "1. „Spalte löschen“ (Test n = 250):\n2,5× höhere Fehlablehnung bleibt",
        "fair_xlabel2": "Beitrag zur Alters-Rekonstruktion (AUC-%)",
        "fair_title2": "2. Warum? 17 Proxys verraten das Alter\n(Rekonstruktions-AUC = 0,80)",
        "fair_dp": "|Δ Bewilligung| (Demogr. Parity)",
        "fair_fpr": "|Δ Fehlablehnung FPR| (Equal Opp.)",
        "fair_ppv": "|Δ Risikotreffer PPV| (Kalibrierung)",
        "fair_xlabel3": r"Risiko-Schwelle $\tau_{\mathrm{Jung}}$ (bei $\tau_{\mathrm{Etabliert}} = 0{,}50$)",
        "fair_ylabel3": "Gruppen-Lücke in %-Punkten (0 = gleich)",
        "fair_title3": "3. Unmöglichkeitssatz (5-Fold CV, n = 1.000):\nKein Punkt bringt alle 3 Lücken auf 0!",
    },
    "en": {
        "tab_models": ["Tree\nDepth 3", "Logistic\nRegression", "Gradient\nBoosting", "Random\nForest"],
        "tab_ylabel": "Test ROC-AUC (%)",
        "tab_title": "1. Structured Table: UCI German Credit",
        "tab_leg_gb": "Glass-Box (intrinsically interpretable)",
        "tab_leg_bb": "Black-Box (tree ensemble)",
        "tab_note": "Gap from Glass-Box to ensemble is only 2.3 to 3.4 pp",
        "vis_models": ["Tree\nDepth 3", "Logist.\nReg.", "Pixel-\nMLP", "Compact\nCNN", "MobileNet\nV2 (Ph. 2)", "ViT-Tiny\n(Lec. 08)"],
        "vis_ylabel": "Patient Test Accuracy (%)",
        "vis_title": "2. Unstructured Raw Images: NIH Malaria (Lec. 08, n = 3,585)",
        "vis_leg_gb": "Glass-Box on raw pixels",
        "vis_leg_mlp": "Fully connected Pixel-MLP",
        "vis_leg_cnn": "Deep vision networks (CNN & ViT)",
        "vis_note": "Raw images: deep nets beat Glass-Box by >30 pp → Post-hoc XAI needed",
        "perm_xlabel": "Relative Importance Share (%)",
        "perm_title": "Tree Gini (Train) vs. Permutation Importance (Test)",
        "perm_leg_gini": "Tree Gini Importance (training splits)",
        "perm_leg_trap": "Gini trap: worthless Random ID (8.0%!)",
        "perm_leg_perm": "Permutation Importance (test set)",
        "lime_a": "LIME line A (narrow radius σ = 0.19)",
        "lime_b": "LIME line B (wide radius σ = 0.58)",
        "lime_star": "Explained instance x*",
        "lime_x1": "Feature $x_1$",
        "lime_x2": "Feature $x_2$",
        "lime_title": "1. LIME: Local Perturbation & Linear Tangent",
        "wf_age": "Age = {age} yrs",
        "wf_chk": "Checking < 0 DM",
        "wf_hist": "History: other credits on time",
        "wf_house": "Housing = Rent",
        "wf_sav": "Savings < 100 DM",
        "wf_dur": "Duration = {dur} mo.",
        "wf_amt": "Amount = {amt:,} DM",
        "wf_rest": "Remaining 12 features",
        "wf_xlabel": "Predicted default risk f(x) in % (50% threshold dashed)",
        "wf_title": "2. TreeSHAP Waterfall: 21-Year-Old Career Starter",
        "wf_base": "Baseline E[f(X)] = {val}",
        "wf_end": "Final f(x) = {val} → Rejected",
        "bee_xlabel1": "Mean absolute contribution mean(|SHAP|) in pp",
        "bee_title1": "1. Global Magnitude: Mean |SHAP| per Feature",
        "bee_xlabel2": "SHAP value in pp (< 0 lowers risk | > 0 raises default risk)",
        "bee_title2": "2. Global Direction (Beeswarm across all 250 test cases)",
        "bee_cbar": ["Low /\nCat. A", "High /\nCat. B"],
        "fm_t1": "1. Input Image (224×224)\nPurple parasite visible",
        "fm_t2": "2. Early Feature Map ({h}×{w})\nSharp cell contour & edge",
        "fm_t3": "3. Early Feature Map ({h}×{w})\nLocal color/interior contrast",
        "fm_t4": "4. Deep Feature Map ({h}×{w})\nAbstract & coarse → unreadable!",
        "fm_t5": "5. Pixel Saliency (trained)\nHighly noisy individual pixels",
        "fm_t6": "6. Guided Backprop (RANDOM net!)\nStill traces cell rim (trap!)",
        "fm_t7": "7. Grad-CAM (trained, Phase 2)\nHits the parasite squarely",
        "fm_t8": "8. Grad-CAM (RANDOM net)\nLoses parasite focus (Sanity OK)",
        "fm_sup": "Why We Need Grad-CAM & the Randomization Test (Sanity Check)",
        "gc_t1": "1. Original Cell (NIH Test)\nPurple parasite visible on right",
        "gc_t2": "2. Phase 1: Frozen Backbone\nPrediction: {p} Infected\nBroad rim focus ({foc})",
        "gc_t3": "3. Phase 2: Upper Blocks Unfrozen\nPrediction: {p} Infected\nPrecise parasite focus ({foc}!)",
        "gc_cbar": ["0.0", "0.5", "1.0"],
        "gc_cats": ["Mini Test\nAccuracy", "Grad-CAM Focus\non Parasite"],
        "gc_p1": "Phase 1 (frozen)",
        "gc_p2": "Phase 2 (fine-tuned)",
        "gc_ylabel": "Value (%)",
        "gc_t4": "4. Accuracy vs. Parasite Focus:\n+{dacc} pp Acc., Focus {f1} → {f2}",
        "vit_t1": "1. Original Cell (224×224)\nSame cell as Grad-CAM (Fig. 9)",
        "vit_t2": "2. ViT-Tiny · Head 1\nBlock 12 (14×14 patches)",
        "vit_t3": "3. ViT-Tiny · Head 2\nBlock 12 (14×14 patches)",
        "vit_t4": "4. ViT-Tiny · Head 3\nBlock 12 (14×14 patches)",
        "vit_t5": "5. 12-Block Attention Rollout\nPrediction: {p} Infected",
        "vit_sup": "ViT-Tiny (Lec. 08, 96.6% Patient Test Accuracy): 14×14 Multi-Head Self-Attention & 12-Block Rollout",
        "fair_young": "Career Starters (≤ 25 yrs)",
        "fair_est": "Established (> 25 yrs)",
        "fair_xticks": ["1. With Age\ncolumn", "2. Age column\ndropped!"],
        "fair_ylabel1": "False rejection of good payers (FPR %)",
        "fair_title1": "1. \"Drop Column\" (Test n = 250):\n2.5× higher false rejection persists",
        "fair_xlabel2": "Contribution to age reconstruction (AUC %)",
        "fair_title2": "2. Why? 17 Proxies Reveal Age\n(Reconstruction AUC = 0.80)",
        "fair_dp": "|Δ Approval| (Demographic Parity)",
        "fair_fpr": "|Δ False Rejection FPR| (Equal Opp.)",
        "fair_ppv": "|Δ Risk Precision PPV| (Calibration)",
        "fair_xlabel3": r"Risk threshold $\tau_{\mathrm{Young}}$ (at $\tau_{\mathrm{Established}} = 0.50$)",
        "fair_ylabel3": "Subgroup gap in pp (0 = equal)",
        "fair_title3": "3. Impossibility (5-Fold CV, n = 1,000):\nNo point brings all 3 gaps to 0!",
    },
}


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    ax.grid(True, color=GRID_COL, linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.2)


def fmt_dec(val: float, digits: int = 2, lang: str = "de") -> str:
    s = f"{val:.{digits}f}".replace("-", "\u2212")
    if lang == "de":
        s = s.replace(".", ",")
    return s


def fmt_pct(val: float, digits: int = 1, lang: str = "de") -> str:
    num = fmt_dec(val, digits, lang)
    return f"{num} %" if lang == "de" else f"{num}%"


def tick_fmt(digits: int = 1, lang: str = "de"):
    def _fmt(v, _pos):
        if abs(v) < 1e-12:
            v = 0.0
        return fmt_dec(v, digits, lang)
    return FuncFormatter(_fmt)


def get_out_dir(lang: str) -> Path:
    out_dir = FIG_DIR / "en" if lang == "en" else FIG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def load_german_credit_models():
    df = pd.read_csv(DATA_GC)
    X = df.drop(columns=["default_risk"])
    y = df["default_risk"].values
    young = (df["age_years"] <= 25).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y * 2 + young
    )
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "string"]).columns.tolist()

    prep_lin = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), cat_cols),
    ])
    prep_tree = ColumnTransformer([
        ("num", "passthrough", num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])

    lr = Pipeline([("prep", prep_lin), ("clf", LogisticRegression(max_iter=1000, random_state=42))]).fit(X_tr, y_tr)
    dt = Pipeline([("prep", prep_tree), ("clf", DecisionTreeClassifier(max_depth=3, random_state=42))]).fit(X_tr, y_tr)
    rf = Pipeline([("prep", prep_tree), ("clf", RandomForestClassifier(n_estimators=300, max_depth=8, random_state=42))]).fit(X_tr, y_tr)
    gb = Pipeline([("prep", prep_tree), ("clf", GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.06, random_state=42))]).fit(X_tr, y_tr)
    return df, X, y, X_tr, X_te, y_tr, y_te, cat_cols, num_cols, lr, dt, rf, gb


def make_fig1_rudin_and_permutation(X_tr, X_te, y_tr, y_te, cat_cols, num_cols, lr, dt, rf, gb, lang: str = "de"):
    L = LABELS[lang]
    F = FEAT_LABELS[lang]
    out_dir = get_out_dir(lang)

    bench = json.loads(BENCH_GCAM.read_text(encoding="utf-8"))
    raw_b = bench.get("rudin_raw_baselines", {})
    dt3_vis = raw_b.get("dt3_raw_acc", 0.6444) * 100.0
    lr_vis = raw_b.get("logreg_raw_acc", 0.6416) * 100.0

    # Dedicated clean 2-panel Rudin-Check: Left = Structured Table, Right = Raw Images (VL 08 patient split)
    fig_r, (ax_t, ax_v) = plt.subplots(
        1, 2, figsize=(13.2, 4.65), facecolor=BG_OUTER, gridspec_kw={"width_ratios": [1.0, 1.25]}
    )
    style_ax(ax_t)
    style_ax(ax_v)

    aucs_tab = [
        roc_auc_score(y_te, dt.predict_proba(X_te)[:, 1]) * 100,
        roc_auc_score(y_te, lr.predict_proba(X_te)[:, 1]) * 100,
        roc_auc_score(y_te, gb.predict_proba(X_te)[:, 1]) * 100,
        roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1]) * 100,
    ]
    lbl_tab = L["tab_models"]
    col_tab = [C_TEAL, C_TEAL, C_BLUE, C_BLUE]
    xt = np.arange(len(lbl_tab))
    bars_t = ax_t.bar(xt, aucs_tab, width=0.58, color=col_tab)
    for b, c in zip(bars_t, col_tab):
        h = b.get_height()
        ax_t.text(b.get_x() + b.get_width() / 2, h + 1.1, fmt_pct(h, 1, lang), ha="center", va="bottom", fontsize=9.2, color=c, fontweight="bold")
    ax_t.set_xticks(xt)
    ax_t.set_xticklabels(lbl_tab, color=TEXT_MAIN, fontsize=9.2)
    ax_t.set_ylim(50, 106)
    ax_t.set_ylabel(L["tab_ylabel"], color=TEXT_MAIN, fontsize=9.8)
    ax_t.set_title(L["tab_title"], color=TEXT_MAIN, fontsize=10.8, fontweight="bold", pad=10)
    ax_t.legend(
        handles=[
            Patch(facecolor=C_TEAL, label=L["tab_leg_gb"]),
            Patch(facecolor=C_BLUE, label=L["tab_leg_bb"]),
        ],
        loc="upper left", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.4,
    )
    ax_t.text(
        0.5, 0.05,
        L["tab_note"],
        transform=ax_t.transAxes, ha="center", va="bottom", fontsize=8.4, color=TEXT_MAIN,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#131920", edgecolor=C_TEAL, alpha=0.95),
    )

    vis_vals = [dt3_vis, lr_vis, 67.9, 95.3, 96.5, 96.6]
    lbl_vis = L["vis_models"]
    col_vis = [C_TEAL, C_TEAL, C_PURPLE, C_AMBER, C_AMBER, C_AMBER]
    xv = np.arange(len(lbl_vis))
    bars_v = ax_v.bar(xv, vis_vals, width=0.58, color=col_vis)
    for b, c in zip(bars_v, col_vis):
        h = b.get_height()
        ax_v.text(b.get_x() + b.get_width() / 2, h + 1.1, fmt_pct(h, 1, lang), ha="center", va="bottom", fontsize=9.0, color=c, fontweight="bold")
    ax_v.set_xticks(xv)
    ax_v.set_xticklabels(lbl_vis, color=TEXT_MAIN, fontsize=8.8)
    ax_v.set_ylim(50, 106)
    ax_v.set_ylabel(L["vis_ylabel"], color=TEXT_MAIN, fontsize=9.8)
    ax_v.set_title(L["vis_title"], color=TEXT_MAIN, fontsize=10.8, fontweight="bold", pad=10)
    ax_v.legend(
        handles=[
            Patch(facecolor=C_TEAL, label=L["vis_leg_gb"]),
            Patch(facecolor=C_PURPLE, label=L["vis_leg_mlp"]),
            Patch(facecolor=C_AMBER, label=L["vis_leg_cnn"]),
        ],
        loc="upper left", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.3,
    )
    ax_v.text(
        0.5, 0.05,
        L["vis_note"],
        transform=ax_v.transAxes, ha="center", va="bottom", fontsize=8.3, color=TEXT_MAIN,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#131920", edgecolor=C_AMBER, alpha=0.95),
    )

    fig_r.tight_layout(pad=1.2)
    out_r = out_dir / "09-rudin-check-spektrum.png"
    fig_r.savefig(out_r, dpi=180, facecolor=BG_OUTER)
    plt.close(fig_r)
    print(f"[{lang}] Saved:", out_r, "vis_vals:", [round(v, 1) for v in vis_vals])

    # Dedicated Permutation vs Gini plot
    rng = np.random.default_rng(42)
    X_tr_id = X_tr.copy()
    X_te_id = X_te.copy()
    X_tr_id["zufalls_antrags_nr"] = rng.integers(100000, 999999, size=len(X_tr_id))
    X_te_id["zufalls_antrags_nr"] = rng.integers(100000, 999999, size=len(X_te_id))

    num_id = num_cols + ["zufalls_antrags_nr"]
    prep_id = ColumnTransformer([
        ("num", "passthrough", num_id),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    rf_id = Pipeline([
        ("prep", prep_id),
        ("clf", RandomForestClassifier(n_estimators=250, max_depth=None, random_state=42)),
    ]).fit(X_tr_id, y_tr)
    rf_id_auc = roc_auc_score(y_te, rf_id.predict_proba(X_te_id)[:, 1])

    enc_names = rf_id.named_steps["prep"].get_feature_names_out()
    gini_raw = rf_id.named_steps["clf"].feature_importances_
    gini_agg = {}
    for col in X_tr_id.columns:
        if col in num_id:
            idxs = [i for i, n in enumerate(enc_names) if n == f"num__{col}"]
        else:
            idxs = [i for i, n in enumerate(enc_names) if n.startswith(f"cat__{col}_")]
        gini_agg[col] = float(gini_raw[idxs].sum())

    perm_id = permutation_importance(rf_id, X_te_id, y_te, scoring="roc_auc", n_repeats=80, random_state=7)
    sig_drop = np.where(perm_id.importances_mean > perm_id.importances_std, perm_id.importances_mean, 0.0)
    perm_pos = np.maximum(sig_drop, 0.0)
    perm_norm = perm_pos / (perm_pos.sum() + 1e-12)
    perm_map = {col: float(perm_norm[i]) for i, col in enumerate(X_tr_id.columns)}

    focus_cols = ["zufalls_antrags_nr", "checking_status", "duration_months", "credit_amount", "purpose", "credit_history"][::-1]
    y_pos = np.arange(len(focus_cols))
    g_vals = [gini_agg[c] * 100 for c in focus_cols]
    p_vals = [perm_map[c] * 100 for c in focus_cols]

    fig_p, ax_p = plt.subplots(1, 1, figsize=(7.6, 4.9), facecolor=BG_OUTER)
    style_ax(ax_p)
    for idx_bar, (c, gv, pv) in enumerate(zip(focus_cols, g_vals, p_vals)):
        g_col = C_WARN if c == "zufalls_antrags_nr" else C_PURPLE
        ax_p.barh(idx_bar + 0.19, gv, height=0.35, color=g_col)
        ax_p.barh(idx_bar - 0.19, pv, height=0.35, color=C_TEAL)
        ax_p.text(gv + 0.7, idx_bar + 0.19, fmt_pct(gv, 1, lang), va="center", fontsize=10.4, color=C_WARN if c == "zufalls_antrags_nr" else TEXT_MUTED, fontweight="bold" if c == "zufalls_antrags_nr" else "normal")
        ax_p.text(max(pv, 0.0) + 0.7, idx_bar - 0.19, fmt_pct(pv, 1, lang), va="center", fontsize=10.4, color=C_TEAL, fontweight="bold")
    ax_p.set_yticks(y_pos)
    ax_p.set_yticklabels([F[c] for c in focus_cols], color=TEXT_MAIN, fontsize=10.5, fontweight="bold")
    ax_p.set_xlim(0, max(max(g_vals), max(p_vals)) * 1.25)
    ax_p.set_xlabel(L["perm_xlabel"], color=TEXT_MAIN, fontsize=10.6)
    ax_p.set_title(L["perm_title"], color=TEXT_MAIN, fontsize=11.8, fontweight="bold", pad=10)
    ax_p.legend(
        handles=[
            Patch(facecolor=C_PURPLE, label=L["perm_leg_gini"]),
            Patch(facecolor=C_WARN, label=L["perm_leg_trap"]),
            Patch(facecolor=C_TEAL, label=L["perm_leg_perm"]),
        ],
        loc="lower right", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=9.2,
    )
    fig_p.tight_layout(pad=1.1)
    out_p = out_dir / "09-permutation-vs-gini.png"
    fig_p.savefig(out_p, dpi=180, facecolor=BG_OUTER)
    plt.close(fig_p)
    print(f"[{lang}] Saved: {out_p} | rf_id_auc={rf_id_auc:.4f} | checking_drop={perm_id.importances_mean[list(X_tr_id.columns).index('checking_status')]:.4f} | id_drop={perm_id.importances_mean[list(X_tr_id.columns).index('zufalls_antrags_nr')]:.4f}")


def make_fig2_lime_vs_shap_waterfall(X, X_tr, X_te, y_te, num_cols, cat_cols, gb, lang: str = "de"):
    L = LABELS[lang]
    F = FEAT_LABELS[lang]
    out_dir = get_out_dir(lang)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), facecolor=BG_OUTER)
    style_ax(ax1)
    style_ax(ax2)

    Xm, ym = make_moons(n_samples=260, noise=0.22, random_state=7)
    mlp = MLPClassifier(hidden_layer_sizes=(24, 24), max_iter=800, random_state=7).fit(Xm, ym)
    gx, gy = np.meshgrid(np.linspace(-1.6, 2.5, 160), np.linspace(-1.0, 1.5, 140))
    zz = mlp.predict_proba(np.c_[gx.ravel(), gy.ravel()])[:, 1].reshape(gx.shape)

    cmap_bg = LinearSegmentedColormap.from_list("lime_bg", ["#1d3342", "#202731", "#403121"])
    ax1.contourf(gx, gy, zz, levels=np.linspace(0, 1, 15), cmap=cmap_bg, alpha=0.85)
    ax1.contour(gx, gy, zz, levels=[0.5], colors=[TEXT_MAIN], linewidths=1.8)

    x_star = np.array([0.08, 0.52])
    rng1 = np.random.default_rng(12)
    pert1 = x_star + rng1.normal(0, 0.22, size=(80, 2))
    d1 = np.linalg.norm(pert1 - x_star, axis=1)
    w1 = np.exp(-(d1 ** 2) / (2 * 0.19 ** 2))
    y_p1 = (mlp.predict_proba(pert1)[:, 1] >= 0.5).astype(int)
    sur1 = LogisticRegression().fit(pert1, y_p1, sample_weight=w1)

    rng2 = np.random.default_rng(99)
    pert2 = x_star + rng2.normal(0, 0.62, size=(80, 2))
    d2 = np.linalg.norm(pert2 - x_star, axis=1)
    w2 = np.exp(-(d2 ** 2) / (2 * 0.58 ** 2))
    y_p2 = (mlp.predict_proba(pert2)[:, 1] >= 0.5).astype(int)
    sur2 = LogisticRegression().fit(pert2, y_p2, sample_weight=w2)

    for pt, wt, yp in zip(pert1, w1, y_p1):
        col = C_AMBER if yp == 1 else C_BLUE
        ax1.scatter(pt[0], pt[1], s=14 + 52 * wt, color=col, alpha=0.72, edgecolors="none")

    xs_line = np.linspace(-0.75, 0.95, 100)
    ys_sur1 = np.clip(-(sur1.coef_[0, 0] * xs_line + sur1.intercept_[0]) / sur1.coef_[0, 1], -0.8, 1.3)
    ys_sur2 = np.clip(-(sur2.coef_[0, 0] * xs_line + sur2.intercept_[0]) / sur2.coef_[0, 1], -0.8, 1.3)
    ax1.plot(xs_line, ys_sur1, "--", color=C_TEAL, lw=2.4, label=L["lime_a"])
    ax1.plot(xs_line, ys_sur2, ":", color=C_PURPLE, lw=2.4, label=L["lime_b"])
    ax1.scatter([x_star[0]], [x_star[1]], s=175, marker="*", color="#ffffff", edgecolors="#111", linewidths=1.0, zorder=6, label=L["lime_star"])

    ax1.set_xlim(-1.4, 2.3)
    ax1.set_ylim(-0.85, 1.35)
    ax1.xaxis.set_major_formatter(tick_fmt(1, lang))
    ax1.yaxis.set_major_formatter(tick_fmt(2, lang))
    ax1.set_xlabel(L["lime_x1"], color=TEXT_MAIN, fontsize=9.5)
    ax1.set_ylabel(L["lime_x2"], color=TEXT_MAIN, fontsize=9.5)
    ax1.set_title(L["lime_title"], color=TEXT_MAIN, fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(loc="lower left", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.0)

    # Panel 2: Real SHAP Waterfall on Kreditantrag 21jaehriger Berufsanfaenger (X_te.iloc[4])
    X_tr_enc = gb.named_steps["prep"].transform(X_tr)
    X_te_enc = gb.named_steps["prep"].transform(X_te)
    enc_names = gb.named_steps["prep"].get_feature_names_out()
    explainer = shap.TreeExplainer(gb.named_steps["clf"], X_tr_enc, model_output="probability")
    shap_vals = explainer.shap_values(X_te_enc)
    base_val = float(np.mean(explainer.expected_value))

    orig_shap = np.zeros((len(X_te), len(X.columns)))
    for j, col in enumerate(X.columns):
        if col in num_cols:
            idxs = [i for i, n in enumerate(enc_names) if n == f"num__{col}"]
        else:
            idxs = [i for i, n in enumerate(enc_names) if n.startswith(f"cat__{col}_")]
        orig_shap[:, j] = shap_vals[:, idxs].sum(axis=1)

    idx_case = 4
    row_case = X_te.iloc[idx_case]
    s_vec = pd.Series(orig_shap[idx_case], index=X.columns)
    top_keys = s_vec.abs().sort_values(ascending=False).head(6).index.tolist()
    rest_val = float(s_vec.drop(index=top_keys).sum())

    val_labels = {
        "age_years": L["wf_age"].format(age=row_case["age_years"]),
        "checking_status": L["wf_chk"],
        "credit_history": L["wf_hist"],
        "housing": L["wf_house"],
        "savings_status": L["wf_sav"],
        "duration_months": L["wf_dur"].format(dur=row_case["duration_months"]),
        "credit_amount": L["wf_amt"].format(amt=row_case["credit_amount"]),
    }

    steps = [(val_labels.get(k, F[k]), float(s_vec[k])) for k in top_keys]
    steps.append((L["wf_rest"], rest_val))

    cur = base_val * 100
    y_idx = np.arange(len(steps))[::-1]
    ax2.axvline(base_val * 100, color=TEXT_MUTED, linestyle=":", lw=1.3)
    ax2.axvline(50.0, color=C_WARN, linestyle="--", lw=1.4)

    for yi, (lbl, dv_prob) in zip(y_idx, steps):
        dv = dv_prob * 100
        nxt = cur + dv
        left = min(cur, nxt)
        width = abs(dv)
        col = C_AMBER if dv >= 0 else C_TEAL
        ax2.barh(yi, width, left=left, height=0.56, color=col, edgecolor="#111820", linewidth=0.8)
        sign_str = f"+{fmt_pct(dv, 1, lang)}" if dv >= 0 else fmt_pct(dv, 1, lang)
        tx = nxt + (1.0 if dv >= 0 else -1.0)
        ha = "left" if dv >= 0 else "right"
        ax2.text(
            tx, yi, sign_str, va="center", ha=ha, fontsize=8.3, color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor=BG_PANEL, edgecolor="none", alpha=0.88),
        )
        cur = nxt

    ax2.set_yticks(y_idx)
    ax2.set_yticklabels([s[0] for s in steps], color=TEXT_MAIN, fontsize=8.7)
    ax2.set_xlim(10, 71)
    ax2.set_ylim(-0.95, len(steps) - 0.15)
    ax2.set_xlabel(L["wf_xlabel"], color=TEXT_MAIN, fontsize=9.3)
    ax2.set_title(L["wf_title"], color=TEXT_MAIN, fontsize=10.3, fontweight="bold", pad=10)
    ax2.text(
        base_val * 100 + 0.7, len(steps) - 0.42, L["wf_base"].format(val=fmt_pct(base_val * 100, 1, lang)),
        color=TEXT_MUTED, fontsize=8.0, ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_OUTER, edgecolor=GRID_COL, alpha=0.9),
    )
    ax2.text(
        cur - 0.8, -0.62, L["wf_end"].format(val=fmt_pct(cur, 1, lang)),
        color=C_AMBER, fontsize=8.3, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_OUTER, edgecolor=C_AMBER, alpha=0.95),
    )

    fig.tight_layout(pad=1.3)
    out = out_dir / "09-lime-vs-shap-mechanik.png"
    fig.savefig(out, dpi=180, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"[{lang}] Saved:", out)


def make_fig3_shap_beeswarm(X, X_tr, X_te, num_cols, cat_cols, gb, lang: str = "de"):
    L = LABELS[lang]
    F = FEAT_LABELS[lang]
    out_dir = get_out_dir(lang)

    X_tr_enc = gb.named_steps["prep"].transform(X_tr)
    X_te_enc = gb.named_steps["prep"].transform(X_te)
    enc_names = gb.named_steps["prep"].get_feature_names_out()
    explainer = shap.TreeExplainer(gb.named_steps["clf"], X_tr_enc, model_output="probability")
    shap_vals = explainer.shap_values(X_te_enc)

    orig_shap = np.zeros((len(X_te), len(X.columns)))
    norm_fval = np.zeros((len(X_te), len(X.columns)))
    cat_order = {
        "checking_status": {"kein_girokonto": 0.1, ">=200_DM": 0.25, "0_bis_200_DM": 0.65, "<0_DM": 1.0},
        "savings_status": {">=1000_DM": 0.0, "500_bis_1000_DM": 0.25, "unbekannt_kein_sparkonto": 0.45, "100_bis_500_DM": 0.7, "<100_DM": 1.0},
        "credit_history": {"kritisches_konto": 0.15, "laufende_puenktlich": 0.45, "fruehere_verzoegerung": 0.75, "alle_hausbank_bezahlt": 0.9, "keine_oder_alle_bezahlt": 1.0},
        "employment_duration": {">=7_jahre": 0.0, "4_bis_7_jahre": 0.25, "1_bis_4_jahre": 0.5, "<1_jahr": 0.85, "arbeitslos": 1.0},
    }
    for j, col in enumerate(X.columns):
        if col in num_cols:
            idxs = [i for i, n in enumerate(enc_names) if n == f"num__{col}"]
            vals = X_te[col].values.astype(float)
            vmin, vmax = np.percentile(vals, 5), np.percentile(vals, 95)
            norm_fval[:, j] = np.clip((vals - vmin) / (vmax - vmin + 1e-9), 0, 1)
        else:
            idxs = [i for i, n in enumerate(enc_names) if n.startswith(f"cat__{col}_")]
            if col in cat_order:
                norm_fval[:, j] = X_te[col].map(cat_order[col]).fillna(0.5).values
            else:
                codes = pd.Categorical(X_te[col]).codes.astype(float)
                norm_fval[:, j] = codes / max(codes.max(), 1.0)
        orig_shap[:, j] = shap_vals[:, idxs].sum(axis=1)

    mean_abs = np.abs(orig_shap).mean(axis=0)
    top_idx = np.argsort(mean_abs)[-8:]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), facecolor=BG_OUTER, gridspec_kw={"width_ratios": [1.0, 1.35]})
    style_ax(ax1)
    style_ax(ax2)

    y_pos = np.arange(len(top_idx))
    vals_pct = mean_abs[top_idx] * 100
    bars = ax1.barh(y_pos, vals_pct, height=0.58, color=C_BLUE)
    for b in bars:
        w = b.get_width()
        ax1.text(w + 0.22, b.get_y() + b.get_height() / 2, fmt_pct(w, 1, lang), va="center", fontsize=8.4, color=TEXT_MAIN, fontweight="bold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([F[X.columns[i]] for i in top_idx], color=TEXT_MAIN, fontsize=9.1)
    ax1.set_xlim(0, vals_pct.max() * 1.25)
    ax1.set_xlabel(L["bee_xlabel1"], color=TEXT_MAIN, fontsize=9.3)
    ax1.set_title(L["bee_title1"], color=TEXT_MAIN, fontsize=10.4, fontweight="bold", pad=10)

    cmap_bee = LinearSegmentedColormap.from_list("bee_calm", [C_BLUE, "#8d7bb8", C_AMBER])
    rng = np.random.default_rng(42)
    ax2.axvline(0.0, color=TEXT_MAIN, linestyle="--", lw=1.1, alpha=0.75)
    sc = None
    for row_y, j in enumerate(top_idx):
        sv = orig_shap[:, j] * 100
        fv = norm_fval[:, j]
        bins = np.linspace(sv.min() - 0.01, sv.max() + 0.01, 18)
        b_idx = np.clip(np.digitize(sv, bins) - 1, 0, len(bins) - 2)
        counts = np.bincount(b_idx, minlength=len(bins))
        scale = 0.28 * (counts[b_idx] / max(counts.max(), 1))
        jitter = rng.uniform(-1.0, 1.0, size=len(sv)) * scale
        sc = ax2.scatter(sv, row_y + jitter, c=fv, cmap=cmap_bee, vmin=0, vmax=1, s=17, alpha=0.86, edgecolors="none")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(["" for _ in top_idx])
    ax2.set_xlabel(L["bee_xlabel2"], color=TEXT_MAIN, fontsize=9.3)
    ax2.set_title(L["bee_title2"], color=TEXT_MAIN, fontsize=10.4, fontweight="bold", pad=10)
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02, fraction=0.035)
    cbar.set_ticks([0.05, 0.95])
    cbar.set_ticklabels(L["bee_cbar"])
    cbar.ax.tick_params(colors=TEXT_MAIN, labelsize=8.3)
    cbar.outline.set_edgecolor(GRID_COL)

    fig.tight_layout(pad=1.3)
    out = out_dir / "09-shap-beeswarm-german-credit.png"
    fig.savefig(out, dpi=180, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"[{lang}] Saved:", out)


def make_fig4_featuremaps_and_sanity(lang: str = "de"):
    L = LABELS[lang]
    out_dir = get_out_dir(lang)

    d = np.load(CACHE_GCAM)
    orig = d["orig_rgb"]
    fe = d["feat_early"]
    fd = d["feat_deep"]
    sal_tr = d["sal_trained"]
    sal_rd = d["sal_rand"]
    cam_tr = d["cam_p2"]
    cam_rd = d["cam_rand"]

    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.2), facecolor=BG_OUTER)

    top_items = [
        (orig, None, L["fm_t1"]),
        (fe[0], "viridis", L["fm_t2"].format(h=fe.shape[1], w=fe.shape[2])),
        (fe[3], "viridis", L["fm_t3"].format(h=fe.shape[1], w=fe.shape[2])),
        (fd[0], "viridis", L["fm_t4"].format(h=fd.shape[1], w=fd.shape[2])),
    ]
    for ax, (im, cm, title) in zip(axes[0], top_items):
        ax.set_facecolor(BG_PANEL)
        if cm is None:
            ax.imshow(im)
        else:
            ax.imshow(im, cmap=cm, interpolation="nearest")
        ax.set_title(title, color=TEXT_MAIN, fontsize=9.3, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID_COL)

    bot_items = [
        (sal_tr, "magma", L["fm_t5"], GRID_COL),
        (sal_rd, "magma", L["fm_t6"], C_WARN),
        (cam_tr, "jet", L["fm_t7"], C_TEAL),
        (cam_rd, "jet", L["fm_t8"], C_BLUE),
    ]
    for ax, (hm, cm, title, border_c) in zip(axes[1], bot_items):
        ax.set_facecolor(BG_PANEL)
        if cm == "jet":
            ax.imshow(orig)
            ax.imshow(hm, cmap="jet", alpha=0.52, vmin=0, vmax=1)
        else:
            ax.imshow(hm, cmap=cm)
        ax.set_title(title, color=C_WARN if border_c == C_WARN else TEXT_MAIN, fontsize=9.2, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(border_c)
            sp.set_linewidth(2.0 if border_c != GRID_COL else 1.0)

    fig.suptitle(
        L["fm_sup"],
        color=TEXT_MAIN, fontsize=11.4, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94], pad=1.1)
    out = out_dir / "09-malaria-featuremaps-sanity.png"
    fig.savefig(out, dpi=180, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"[{lang}] Saved:", out)


def make_fig5_malaria_gradcam_comparison(lang: str = "de"):
    L = LABELS[lang]
    out_dir = get_out_dir(lang)

    d = np.load(CACHE_GCAM)
    bench = json.loads(BENCH_GCAM.read_text(encoding="utf-8"))
    best = bench["best_cell"]
    orig = d["orig_rgb"]
    cam1 = d["cam_p1"]
    cam2 = d["cam_p2"]

    p1_pct = best["p1"] * 100.0
    p2_pct = best["p2"] * 100.0
    acc1_pct = bench["mini_acc_p1"] * 100.0
    acc2_pct = bench["mini_acc_p2"] * 100.0
    foc1_pct = best["parasite_focus_p1"] * 100.0
    foc2_pct = best["parasite_focus_p2"] * 100.0
    d_acc = acc2_pct - acc1_pct

    fig, axes = plt.subplots(
        1, 5, figsize=(13.6, 4.45), facecolor=BG_OUTER,
        gridspec_kw={"width_ratios": [1, 1, 1, 0.055, 1.18]},
    )

    axes[0].imshow(orig)
    axes[0].set_title(L["gc_t1"], color=TEXT_MAIN, fontsize=9.2, fontweight="bold", pad=7)

    axes[1].imshow(orig)
    axes[1].imshow(cam1, cmap="jet", alpha=0.52, vmin=0, vmax=1)
    axes[1].set_title(
        L["gc_t2"].format(p=fmt_pct(p1_pct, 1, lang), foc=fmt_pct(foc1_pct, 1, lang)),
        color=C_WARN, fontsize=9.0, fontweight="bold", pad=7,
    )

    axes[2].imshow(orig)
    im_hm = axes[2].imshow(cam2, cmap="jet", alpha=0.52, vmin=0, vmax=1)
    axes[2].set_title(
        L["gc_t3"].format(p=fmt_pct(p2_pct, 1, lang), foc=fmt_pct(foc2_pct, 1, lang)),
        color=C_TEAL, fontsize=9.0, fontweight="bold", pad=7,
    )

    for j, bcol in [(0, GRID_COL), (1, C_WARN), (2, C_TEAL)]:
        axes[j].set_xticks([])
        axes[j].set_yticks([])
        for sp in axes[j].spines.values():
            sp.set_color(bcol)
            sp.set_linewidth(2.2 if j > 0 else 1.0)

    cbar = fig.colorbar(im_hm, cax=axes[3])
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(L["gc_cbar"])
    cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=8.0)
    cbar.outline.set_edgecolor(GRID_COL)

    ax4 = axes[4]
    style_ax(ax4)
    cats = L["gc_cats"]
    p1_vals = [acc1_pct, foc1_pct]
    p2_vals = [acc2_pct, foc2_pct]
    xx = np.arange(len(cats))
    w = 0.35
    b1 = ax4.bar(xx - w / 2 - 0.02, p1_vals, width=w, color=C_PURPLE, label=L["gc_p1"])
    b2 = ax4.bar(xx + w / 2 + 0.02, p2_vals, width=w, color=C_TEAL, label=L["gc_p2"])
    for b in b1:
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width() / 2, h + 1.8, fmt_pct(h, 1, lang), ha="center", fontsize=8.4, color=C_PURPLE, fontweight="bold")
    for b in b2:
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width() / 2, h + 1.8, fmt_pct(h, 1, lang), ha="center", fontsize=8.4, color=C_TEAL, fontweight="bold")
    ax4.set_xticks(xx)
    ax4.set_xticklabels(cats, color=TEXT_MAIN, fontsize=8.9)
    ax4.set_ylim(0, 128)
    ax4.set_yticks([0, 20, 40, 60, 80, 100])
    ax4.set_ylabel(L["gc_ylabel"], color=TEXT_MAIN, fontsize=9.1)
    ax4.set_title(
        L["gc_t4"].format(
            dacc=fmt_dec(d_acc, 1, lang),
            f1=fmt_dec(foc1_pct, 1, lang),
            f2=fmt_pct(foc2_pct, 1, lang),
        ),
        color=TEXT_MAIN, fontsize=9.2, fontweight="bold", pad=7,
    )
    ax4.legend(loc="upper center", ncol=1, facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.0, framealpha=0.95)

    fig.tight_layout(pad=1.35)
    out = out_dir / "09-malaria-gradcam-vergleich.png"
    fig.savefig(out, dpi=180, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"[{lang}] Saved: {out} | acc: {acc1_pct:.1f}%->{acc2_pct:.1f}% | foc: {foc1_pct:.1f}%->{foc2_pct:.1f}% | p: {p1_pct:.1f}%->{p2_pct:.1f}%")


def make_fig6_vit_attention_heads(lang: str = "de"):
    """Unified Dark-Theme Vision Transformer (ViT-Tiny aus VL 08) Multi-Head Self-Attention
    auf derselben infizierten Malariazelle wie Abb. 9 (14x14 Patches a 16x16 Pixel)."""
    L = LABELS[lang]
    out_dir = get_out_dir(lang)

    d = np.load(CACHE_GCAM)
    orig = d["orig_rgb"]
    heads = d["vit_heads"]       # (3, 14, 14)
    rollout = d["vit_rollout"]   # (14, 14)
    vit_p = float(d["vit_prob_inf"]) * 100.0

    from PIL import Image
    def _up_cell(m, clip_corners: bool = False):
        a = m.copy()
        if clip_corners:
            # 4 schwarze Eck-Patches (Attention-Sinks im Null-Hintergrund) fuer klare Zell-Farbskala kappen
            inner = a[1:-1, 1:-1]
            scale = max(float(inner.max()), 1e-8)
            a = np.clip(a / scale, 0.0, 1.0)
        u8 = np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)
        return np.asarray(Image.fromarray(u8).resize((224, 224), Image.BICUBIC), dtype=np.float32) / 255.0

    fig, axes = plt.subplots(1, 5, figsize=(13.6, 3.35), facecolor=BG_OUTER)
    items = [
        (None, L["vit_t1"], GRID_COL),
        (_up_cell(heads[0], True), L["vit_t2"], C_PURPLE),
        (_up_cell(heads[1], True), L["vit_t3"], C_PURPLE),
        (_up_cell(heads[2], True), L["vit_t4"], C_PURPLE),
        (_up_cell(rollout, False), L["vit_t5"].format(p=fmt_pct(vit_p, 1, lang)), C_TEAL),
    ]
    for ax, (hm, title, bcol) in zip(axes, items):
        ax.set_facecolor(BG_PANEL)
        ax.imshow(orig)
        if hm is not None:
            ax.imshow(hm, cmap="jet", alpha=0.52, vmin=0, vmax=1)
        ax.set_title(title, color=C_TEAL if bcol == C_TEAL else TEXT_MAIN, fontsize=8.8, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(bcol)
            sp.set_linewidth(2.0 if bcol != GRID_COL else 1.0)

    fig.suptitle(
        L["vit_sup"],
        color=TEXT_MAIN, fontsize=10.8, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92], pad=0.9)
    out = out_dir / "09-vit-attention-heads.png"
    fig.savefig(out, dpi=180, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"[{lang}] Saved:", out)


def make_fig7_fairness_proxy_audit(X_tr, X_te, y_tr, y_te, num_cols, cat_cols, gb, lang: str = "de"):
    L = LABELS[lang]
    F = FEAT_LABELS[lang]
    out_dir = get_out_dir(lang)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.7), facecolor=BG_OUTER)
    for ax in (ax1, ax2, ax3):
        style_ax(ax)

    is_young = (X_te["age_years"].values <= 25)
    p_with = gb.predict_proba(X_te)[:, 1]

    num_no = [c for c in num_cols if c != "age_years"]
    prep_no = ColumnTransformer([
        ("num", "passthrough", num_no),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    gb_no = Pipeline([
        ("prep", prep_no),
        ("clf", GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.06, random_state=42)),
    ]).fit(X_tr.drop(columns=["age_years"]), y_tr)
    p_no = gb_no.predict_proba(X_te.drop(columns=["age_years"]))[:, 1]

    def calc_fpr_app(probs, mask, t=0.50):
        yt = y_te[mask]
        yh = (probs[mask] >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, yh, labels=[0, 1]).ravel()
        return (yh == 0).mean() * 100, (fp / (fp + tn)) * 100, (tp / max(tp + fp, 1)) * 100

    _, fpr_y_w, _ = calc_fpr_app(p_with, is_young, 0.50)
    _, fpr_e_w, _ = calc_fpr_app(p_with, ~is_young, 0.50)
    _, fpr_y_n, _ = calc_fpr_app(p_no, is_young, 0.50)
    _, fpr_e_n, _ = calc_fpr_app(p_no, ~is_young, 0.50)

    xx = np.arange(2)
    w = 0.34
    b_y = ax1.bar(xx - w / 2, [fpr_y_w, fpr_y_n], width=w, color=C_AMBER, label=L["fair_young"])
    b_e = ax1.bar(xx + w / 2, [fpr_e_w, fpr_e_n], width=w, color=C_BLUE, label=L["fair_est"])
    for b in b_y:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, fmt_pct(h, 1, lang), ha="center", fontsize=8.5, color=C_AMBER, fontweight="bold")
    for b in b_e:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, fmt_pct(h, 1, lang), ha="center", fontsize=8.5, color=C_BLUE, fontweight="bold")
    ax1.set_xticks(xx)
    ax1.set_xticklabels(L["fair_xticks"], color=TEXT_MAIN, fontsize=9.0)
    ax1.set_ylim(0, 46)
    ax1.set_ylabel(L["fair_ylabel1"], color=TEXT_MAIN, fontsize=9.1)
    ax1.set_title(L["fair_title1"], color=TEXT_MAIN, fontsize=10.0, fontweight="bold", pad=9)
    ax1.legend(loc="upper right", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.1)

    proxy_clf = Pipeline([
        ("prep", prep_no),
        ("clf", GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)),
    ]).fit(X_tr.drop(columns=["age_years"]), (X_tr["age_years"] <= 25).astype(int))
    perm_px = permutation_importance(
        proxy_clf, X_te.drop(columns=["age_years"]), (X_te["age_years"] <= 25).astype(int),
        scoring="roc_auc", n_repeats=25, random_state=42,
    )
    cols_no = X_te.drop(columns=["age_years"]).columns
    top_px = np.argsort(perm_px.importances_mean)[-6:]
    vals_px = np.maximum(perm_px.importances_mean[top_px], 0.002) * 100
    yp = np.arange(len(top_px))
    bars_px = ax2.barh(yp, vals_px, height=0.55, color=C_PURPLE)
    for b in bars_px:
        wv = b.get_width()
        ax2.text(wv + 0.25, b.get_y() + b.get_height() / 2, f"+{fmt_pct(wv, 1, lang)}", va="center", fontsize=8.2, color=TEXT_MAIN, fontweight="bold")
    ax2.set_yticks(yp)
    ax2.set_yticklabels([F[cols_no[i]] for i in top_px], color=TEXT_MAIN, fontsize=8.6)
    ax2.set_xlim(0, vals_px.max() * 1.28)
    ax2.set_xlabel(L["fair_xlabel2"], color=TEXT_MAIN, fontsize=9.0)
    ax2.set_title(L["fair_title2"], color=TEXT_MAIN, fontsize=10.0, fontweight="bold", pad=9)

    X_all = pd.concat([X_tr, X_te], ignore_index=True)
    y_all = np.concatenate([y_tr, y_te])
    young_all = (X_all["age_years"].values <= 25)
    p_cv = cross_val_predict(gb, X_all, y_all, cv=5, method="predict_proba")[:, 1]

    def calc_all(probs, mask, t):
        yt = y_all[mask]
        yh = (probs[mask] >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, yh, labels=[0, 1]).ravel()
        return (yh == 0).mean() * 100, (fp / (fp + tn)) * 100, (tp / max(tp + fp, 1)) * 100

    ts = np.linspace(0.32, 0.80, 95)
    dp_gaps, fpr_gaps, ppv_gaps = [], [], []
    for ty in ts:
        app_y, fpr_y, ppv_y = calc_all(p_cv, young_all, ty)
        app_e, fpr_e, ppv_e = calc_all(p_cv, ~young_all, 0.50)
        dp_gaps.append(abs(app_y - app_e))
        fpr_gaps.append(abs(fpr_y - fpr_e))
        ppv_gaps.append(abs(ppv_y - ppv_e))

    ax3.plot(ts, dp_gaps, color=C_BLUE, lw=2.2, label=L["fair_dp"])
    ax3.plot(ts, fpr_gaps, color=C_TEAL, lw=2.2, label=L["fair_fpr"])
    ax3.plot(ts, ppv_gaps, color=C_AMBER, lw=2.2, label=L["fair_ppv"])
    ax3.axvline(0.50, color=TEXT_MUTED, linestyle=":", lw=1.2)
    ax3.axhline(0.0, color=GRID_COL, lw=1.0)
    ax3.xaxis.set_major_formatter(tick_fmt(1, lang))
    ax3.set_xlabel(L["fair_xlabel3"], color=TEXT_MAIN, fontsize=9.0)
    ax3.set_ylabel(L["fair_ylabel3"], color=TEXT_MAIN, fontsize=8.9)
    ax3.set_ylim(-1, 42)
    ax3.set_title(L["fair_title3"], color=TEXT_MAIN, fontsize=9.6, fontweight="bold", pad=9)
    ax3.legend(loc="upper right", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=7.5, framealpha=0.96)

    fig.tight_layout(pad=1.15)
    out = out_dir / "09-fairness-proxy-audit.png"
    fig.savefig(out, dpi=180, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"[{lang}] Saved:", out)


def main():
    parser = argparse.ArgumentParser(description="Generate Lecture 09 figures in DE and/or EN.")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]

    df, X, y, X_tr, X_te, y_tr, y_te, cat_cols, num_cols, lr, dt, rf, gb = load_german_credit_models()
    for lang in langs:
        make_fig1_rudin_and_permutation(X_tr, X_te, y_tr, y_te, cat_cols, num_cols, lr, dt, rf, gb, lang=lang)
        make_fig2_lime_vs_shap_waterfall(X, X_tr, X_te, y_te, num_cols, cat_cols, gb, lang=lang)
        make_fig3_shap_beeswarm(X, X_tr, X_te, num_cols, cat_cols, gb, lang=lang)
        make_fig4_featuremaps_and_sanity(lang=lang)
        make_fig5_malaria_gradcam_comparison(lang=lang)
        make_fig6_vit_attention_heads(lang=lang)
        make_fig7_fairness_proxy_audit(X_tr, X_te, y_tr, y_te, num_cols, cat_cols, gb, lang=lang)


if __name__ == "__main__":
    main()
