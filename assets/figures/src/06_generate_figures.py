#!/usr/bin/env python3
"""Reproducible figure generation script for Lecture 06 (Model Evaluation & Common Failure Modes).

Generates all 8 concept and real-data figures for Chapter 06:
1. 06-bias-varianz-kurve.png
2. 06-krankenhaus-konfusionsmatrix-schwelle.png
3. 06-roc-vs-pr-kurve.png
4. 06-roc-kurve-einzeln.png
5. 06-pr-kurve-einzeln.png
6. 06-bank-leakage-und-drift.png
7. 06-bank-gewinnkurve.png
8. 06-aws-referenzarchitektur-annotiert.png

Usage:
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python assets/figures/src/06_generate_figures.py --lang de|en|all
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    roc_auc_score, average_precision_score
)

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / "assets" / "figures"
DATA_DIR = ROOT / "datasets"

BG_OUTER = "#14171c"
BG_PANEL = "#1b2028"
GRID_COL = "#28303c"
TEXT_MAIN = "#f0f3f6"
TEXT_MUTED = "#aeb6c0"
C_BLUE = "#4fa3c7"
C_TEAL = "#5fb49c"
C_AMBER = "#e0a952"
C_WARN = "#d96b5c"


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
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.3)


def style_legend(ax: plt.Axes, loc: str = "best", fontsize: float = 8.6) -> None:
    leg = ax.legend(loc=loc, frameon=True, fontsize=fontsize)
    leg.get_frame().set_facecolor("#12161c")
    leg.get_frame().set_edgecolor("#334050")
    for t in leg.get_texts():
        t.set_color(TEXT_MAIN)


def fmt_dec(val: float, digits: int = 3, lang: str = "de") -> str:
    s = f"{val:.{digits}f}"
    return s.replace(".", ",") if lang == "de" else s


def fmt_pct(val: float, digits: int = 1, lang: str = "de") -> str:
    if lang == "de":
        return f"{val:.{digits}f} %".replace(".", ",")
    return f"{val:.{digits}f}%"


def fmt_int(val: int | float, lang: str = "de") -> str:
    s = f"{val:,.0f}"
    return s.replace(",", ".") if lang == "de" else s


def build_bias_variance_curve(lang: str) -> None:
    x = np.linspace(1.0, 10.0, 300)
    bias2 = 0.34 * np.exp(-0.55 * (x - 1.0)) + 0.03
    variance = 0.012 * np.exp(0.39 * (x - 1.0))
    noise = 0.055
    train_err = 0.33 * np.exp(-0.52 * (x - 1.0)) + 0.022
    val_err = bias2 + variance + noise
    baseline_err = 0.42

    opt_idx = int(np.argmin(val_err))
    x_opt, y_opt = x[opt_idx], val_err[opt_idx]

    L = {
        "de": {
            "baseline": "Baseline (Dummy)",
            "train": "Trainingsfehler",
            "val": "Validierungs- / Testfehler (U-Kurve)",
            "b1": "1. Underfitting\n(Hoher Bias: zu starr)",
            "b2": "2. Bestes Modell\n(Generalisierung)",
            "b3": "3. Overfitting\n(Hohe Varianz: Rauschen)",
            "opt": "Optimum: Kleinster Fehler\nauf ungesehenen Daten",
            "gap": "Große Lücke:\nTrainingsdaten\nauswendig gelernt!",
            "xticks": ["Sehr einfach\n(Gerade / Tiefe 1)", "Ausgewogen\n(Flacher Wald / Ridge)", "Sehr komplex\n(Tiefer Einzelbaum)"],
            "ylabel": "Vorhersagefehler (Loss / Fehlerrate)",
            "title": "Der Bias-Varianz-Kompromiß: Warum Trainingsfehler allein täuschen",
        },
        "en": {
            "baseline": "Baseline (Dummy)",
            "train": "Training Error",
            "val": "Validation / Test Error (U-Curve)",
            "b1": "1. Underfitting\n(High Bias: too rigid)",
            "b2": "2. Best Model\n(Generalization)",
            "b3": "3. Overfitting\n(High Variance: noise)",
            "opt": "Optimum: Lowest error\non unseen data",
            "gap": "Large gap:\nTraining data\nmemorized!",
            "xticks": ["Very simple\n(Line / Depth 1)", "Balanced\n(Shallow Forest / Ridge)", "Very complex\n(Deep Single Tree)"],
            "ylabel": "Prediction Error (Loss / Error Rate)",
            "title": "The Bias-Variance Trade-off: Why Training Error Alone Misleads",
        },
    }[lang]

    fig, ax = plt.subplots(figsize=(8.0, 4.55), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)
    style_ax(ax)

    ax.axvspan(1.0, 3.3, color=C_AMBER, alpha=0.08)
    ax.axvspan(3.3, 6.2, color=C_TEAL, alpha=0.09)
    ax.axvspan(6.2, 10.0, color=C_WARN, alpha=0.09)

    ax.axhline(baseline_err, color="#8a94a0", linestyle="--", linewidth=1.4, label=L["baseline"])
    ax.plot(x, train_err, color=C_BLUE, linewidth=2.5, label=L["train"])
    ax.plot(x, val_err, color=C_WARN, linewidth=2.7, label=L["val"])
    ax.axvline(x_opt, color=C_TEAL, linestyle=":", linewidth=1.6)
    ax.scatter([x_opt], [y_opt], color=C_TEAL, s=85, zorder=7, edgecolor="#ffffff", linewidth=1.3)

    box_kw = dict(boxstyle="round,pad=0.32", facecolor="#12161c", linewidth=1.1)
    ax.text(2.15, 0.468, L["b1"], color=C_AMBER, fontsize=8.9, fontweight="bold",
            ha="center", va="center", bbox=dict(**box_kw, edgecolor=C_AMBER))
    ax.text(4.75, 0.468, L["b2"], color=C_TEAL, fontsize=8.9, fontweight="bold",
            ha="center", va="center", bbox=dict(**box_kw, edgecolor=C_TEAL))
    ax.text(8.1, 0.468, L["b3"], color=C_WARN, fontsize=8.9, fontweight="bold",
            ha="center", va="center", bbox=dict(**box_kw, edgecolor=C_WARN))

    ax.annotate(L["opt"], xy=(x_opt, y_opt), xytext=(x_opt + 0.55, y_opt - 0.085),
                color=C_TEAL, fontsize=8.8, fontweight="bold",
                bbox=dict(**box_kw, edgecolor=C_TEAL),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3))

    ax.annotate(L["gap"], xy=(8.9, val_err[262]), xytext=(6.25, 0.335),
                color=C_WARN, fontsize=8.6, fontweight="bold",
                bbox=dict(**box_kw, edgecolor=C_WARN),
                arrowprops=dict(arrowstyle="->", color=C_WARN, lw=1.2))

    ax.set_xlim(1.0, 10.0)
    ax.set_ylim(0.0, 0.54)
    ax.set_xticks([1.5, 4.75, 8.8])
    ax.set_xticklabels(L["xticks"], color=TEXT_MAIN, fontsize=8.9)
    ax.set_ylabel(L["ylabel"], color=TEXT_MUTED, fontsize=9.6)
    ax.set_title(L["title"], color=TEXT_MAIN, fontsize=10.8, fontweight="bold", pad=28)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.115), ncol=3,
                    frameon=True, fontsize=8.3, columnspacing=1.4, handlelength=1.9)
    leg.get_frame().set_facecolor("#12161c")
    leg.get_frame().set_edgecolor("#334050")
    for t in leg.get_texts():
        t.set_color(TEXT_MAIN)

    plt.tight_layout(pad=1.1)
    fig.savefig(out_dir_for(lang) / "06-bias-varianz-kurve.png", facecolor=BG_OUTER)
    plt.close(fig)


def _prepare_krankenhaus():
    df = pd.read_csv(DATA_DIR / "krankenhaus.csv")
    df["SEX"] = df["SEX"].map({"F": 1, "M": 0})
    y = df["SOURCE"].map({"in": 1, "out": 0}).to_numpy()
    X = df.drop(columns=["SOURCE"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

    rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr)
    probs = rf.predict_proba(X_te)[:, 1]
    preds_default = rf.predict(X_te)  # exact continuity with VL 05 (p > 0.50 -> 346 TP, 189 FN)
    return y_te, probs, preds_default


def build_krankenhaus_confusion_and_threshold(kh_data, lang: str) -> None:
    y_te, probs, preds_default = kh_data
    tn, fp, fn, tp = confusion_matrix(y_te, preds_default).ravel()

    rec_30 = ((probs >= 0.30).astype(int) & (y_te == 1)).sum() / (y_te == 1).sum() * 100
    fn_30 = int(((probs < 0.30) & (y_te == 1)).sum())

    L = {
        "de": {
            "xticks": ["Vorhersage: ambulant (0)", "Vorhersage: stationär (1)"],
            "yticks": ["Wahr: stationär (1)\n(535 Kranke)", "Wahr: ambulant (0)\n(789 Ambulante)"],
            "tn_sub": "Korrekt ambulant\n(Spezifität: 83,7 %)",
            "fp_sub": "Vorsichts-Check\n(Fehlalarm)",
            "fn_sub": "Übersehene Notfälle!\n(35,3 % verpaßt)",
            "tp_sub": "Korrekt stationär\n(Recall: 64,7 %)",
            "cm_title": "Konfusionsmatrix bei Standardschwelle 0,50\n(Random Forest auf 1.324 Klinik-Testfällen)",
            "l_rec": "Recall / Sensitivität (erkannte stationäre Fälle)",
            "l_prec": "Precision (Trefferquote unter Einweisungen)",
            "l_acc": "Gesamt-Accuracy (alle 1.324 Patienten)",
            "ann_30": f"Klinik-Schwelle τ = 0,30:\nRecall steigt auf {fmt_pct(rec_30, 1, 'de')}\n(nur noch {fn_30} statt 189 verpaßt!)",
            "ann_50": "Standard τ = 0,50:\nRecall nur 64,7 %\n(189 Notfälle verpaßt)",
            "xlabel": "Entscheidungsschwellenwert τ (stationär ab p ≥ τ)",
            "ylabel": "Kennzahl auf Testdaten (%)",
            "r_title": "Schwellenwert-Steuerung: Mehr Notfälle durch kleineres τ",
        },
        "en": {
            "xticks": ["Predicted: outpatient (0)", "Predicted: inpatient (1)"],
            "yticks": ["Actual: inpatient (1)\n(535 inpatients)", "Actual: outpatient (0)\n(789 outpatients)"],
            "tn_sub": "Correct outpatient\n(Specificity: 83.7%)",
            "fp_sub": "Precautionary check\n(False alarm)",
            "fn_sub": "Missed emergencies!\n(35.3% missed)",
            "tp_sub": "Correct inpatient\n(Recall: 64.7%)",
            "cm_title": "Confusion Matrix at Default Threshold 0.50\n(Random Forest on 1,324 Hospital Test Cases)",
            "l_rec": "Recall / Sensitivity (caught inpatient cases)",
            "l_prec": "Precision (hit rate among admissions)",
            "l_acc": "Overall Accuracy (all 1,324 patients)",
            "ann_30": f"Clinical threshold τ = 0.30:\nRecall rises to {fmt_pct(rec_30, 1, 'en')}\n(only {fn_30} instead of 189 missed!)",
            "ann_50": "Default τ = 0.50:\nRecall only 64.7%\n(189 emergencies missed)",
            "xlabel": "Decision threshold τ (inpatient if p ≥ τ)",
            "ylabel": "Test Set Metric (%)",
            "r_title": "Threshold Control: Catch More Emergencies via Lower τ",
        },
    }[lang]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.75), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.22]})
    fig.patch.set_facecolor(BG_OUTER)

    ax = axes[0]
    ax.set_facecolor(BG_PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(L["xticks"], color=TEXT_MAIN, fontsize=9.1, fontweight="bold")
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(L["yticks"], color=TEXT_MAIN, fontsize=9.0, fontweight="bold")
    ax.tick_params(length=0)

    cells = [
        (0, 1, "True Negative (TN)", f"{tn}", L["tn_sub"], "#1e3340", C_BLUE, C_BLUE),
        (1, 1, "False Positive (FP)", f"{fp}", L["fp_sub"], "#332a1c", C_AMBER, C_AMBER),
        (0, 0, "False Negative (FN)", f"{fn}", L["fn_sub"], "#3b1f20", C_WARN, C_WARN),
        (1, 0, "True Positive (TP)", f"{tp}", L["tp_sub"], "#1b3630", C_TEAL, C_TEAL),
    ]
    for cx, cy, title, cnt, sub, bg, border, tcol in cells:
        rect = plt.Rectangle((cx + 0.05, cy + 0.06), 0.90, 0.88, facecolor=bg, edgecolor=border, linewidth=2.0)
        ax.add_patch(rect)
        ax.text(cx + 0.50, cy + 0.77, title, ha="center", va="center", color=tcol, fontsize=9.2, fontweight="bold")
        ax.text(cx + 0.50, cy + 0.50, cnt, ha="center", va="center", color=TEXT_MAIN, fontsize=18.5, fontweight="bold")
        ax.text(cx + 0.50, cy + 0.21, sub, ha="center", va="center", color=TEXT_MUTED, fontsize=8.3)

    ax.set_title(L["cm_title"], color=TEXT_MAIN, fontsize=10.3, fontweight="bold", pad=10)

    ax2 = axes[1]
    style_ax(ax2)
    thrs = np.linspace(0.10, 0.85, 151)
    recs, precs, accs = [], [], []
    for t in thrs:
        pr = (probs > t).astype(int) if abs(t - 0.50) < 1e-6 else (probs >= t).astype(int)
        c_tn, c_fp, c_fn, c_tp = confusion_matrix(y_te, pr).ravel()
        recs.append(c_tp / (c_tp + c_fn) * 100)
        precs.append(c_tp / max(c_tp + c_fp, 1) * 100)
        accs.append((c_tp + c_tn) / len(y_te) * 100)

    ax2.plot(thrs, recs, color=C_TEAL, linewidth=2.6, label=L["l_rec"])
    ax2.plot(thrs, precs, color=C_AMBER, linewidth=2.3, label=L["l_prec"])
    ax2.plot(thrs, accs, color=C_BLUE, linewidth=2.0, linestyle="--", label=L["l_acc"])

    ax2.axvline(0.50, color="#8a94a0", linestyle=":", linewidth=1.5)
    ax2.axvline(0.30, color=C_TEAL, linestyle="-.", linewidth=1.7)
    ax2.scatter([0.50, 0.30], [64.7, rec_30], color=[C_WARN, C_TEAL], s=75, zorder=7, edgecolor="#ffffff", linewidth=1.2)

    box_kw = dict(boxstyle="round,pad=0.30", facecolor="#12161c", linewidth=1.1)
    ax2.annotate(L["ann_30"], xy=(0.30, rec_30), xytext=(0.35, 88.5),
                 color=C_TEAL, fontsize=8.5, fontweight="bold",
                 bbox=dict(**box_kw, edgecolor=C_TEAL),
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.2))
    ax2.annotate(L["ann_50"], xy=(0.50, 64.7), xytext=(0.55, 45.0),
                 color=C_WARN, fontsize=8.5, fontweight="bold",
                 bbox=dict(**box_kw, edgecolor=C_WARN),
                 arrowprops=dict(arrowstyle="->", color=C_WARN, lw=1.2))

    ax2.set_xlim(0.10, 0.85)
    ax2.set_ylim(24, 101)
    ax2.set_xlabel(L["xlabel"], color=TEXT_MUTED, fontsize=9.4)
    ax2.set_ylabel(L["ylabel"], color=TEXT_MUTED, fontsize=9.4)
    ax2.set_title(L["r_title"], color=TEXT_MAIN, fontsize=10.1, fontweight="bold", pad=10)
    style_legend(ax2, loc="lower left", fontsize=8.0)

    plt.tight_layout(pad=1.2)
    fig.savefig(out_dir_for(lang) / "06-krankenhaus-konfusionsmatrix-schwelle.png", facecolor=BG_OUTER)
    plt.close(fig)


def _prepare_bank_models():
    bm = pd.read_csv(DATA_DIR / "bank_marketing.csv", sep=";")
    y = (bm["y"] == "yes").astype(int).to_numpy()
    X_with = bm.drop(columns=["y"])
    X_clean = bm.drop(columns=["y", "duration"])

    def make_pipe(df_X):
        cat_cols = df_X.select_dtypes(include=["object", "string"]).columns.tolist()
        num_cols = df_X.select_dtypes(exclude=["object", "string"]).columns.tolist()
        prep = ColumnTransformer([
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ])
        return make_pipeline(prep, HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=200, random_state=42))

    X_tr, X_te, y_tr, y_te = train_test_split(X_clean, y, test_size=0.30, random_state=42, stratify=y)
    mdl_clean = make_pipe(X_clean).fit(X_tr, y_tr)
    p_clean = mdl_clean.predict_proba(X_te)[:, 1]

    Xl_tr, Xl_te, yl_tr, yl_te = train_test_split(X_with, y, test_size=0.30, random_state=42, stratify=y)
    mdl_leak = make_pipe(X_with).fit(Xl_tr, yl_tr)
    p_leak = mdl_leak.predict_proba(Xl_te)[:, 1]

    s_idx = int(len(bm) * 0.70)
    mdl_chr = make_pipe(X_clean).fit(X_clean.iloc[:s_idx], y[:s_idx])
    p_chr = mdl_chr.predict_proba(X_clean.iloc[s_idx:])[:, 1]
    y_chr_te = y[s_idx:]

    return (y_te, p_clean), (yl_te, p_leak), (y_chr_te, p_chr)


def build_roc_vs_pr_curves(clean_pair, lang: str) -> None:
    y_te, probs = clean_pair
    fpr, tpr, _ = roc_curve(y_te, probs)
    prec, rec, _ = precision_recall_curve(y_te, probs)
    roc_auc = roc_auc_score(y_te, probs)
    pr_auc = average_precision_score(y_te, probs)
    base_rate = y_te.mean()

    pr_10 = (probs >= 0.10).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pr_10).ravel()
    fpr_10, tpr_10 = fp / (fp + tn), tp / (tp + fn)
    prec_10 = tp / (tp + fp)
    fp_str = fmt_int(fp, lang)
    calls_str = fmt_int(tp + fp, lang)

    L = {
        "de": {
            "roc_lbl": f"Bank-Modell ohne Leakage (ROC-AUC = {fmt_dec(roc_auc, 3, 'de')})",
            "roc_lbl_s": f"Bank-Modell (ROC-AUC = {fmt_dec(roc_auc, 3, 'de')})",
            "roc_rand": "Zufallsraten (ROC-AUC = 0,500)",
            "roc_ann": f"Bei τ = 0,10:\nFPR wirkt klein ({fmt_pct(fpr_10*100, 1, 'de')}),\naber das sind {fp_str} Fehlalarme!",
            "roc_ann_s": f"Schwelle τ = 0,10:\nRecall = {fmt_pct(tpr_10*100, 1, 'de')}\nFPR = {fmt_pct(fpr_10*100, 1, 'de')} ({fp_str} Fehlalarme!)",
            "roc_x": "Falsch-Positiv-Rate FPR = FP / (FP + TN)",
            "roc_y": "Sensitivität / Recall TPR = TP / (TP + FN)",
            "roc_t": "1. ROC-Kurve: Wirkt bei 88,7 % Negativen sehr hoch",
            "roc_ts": "ROC-Kurve (12.357 Bank-Testkunden, 88,7 % Nicht-Käufer)",
            "pr_lbl": f"Gleiches Modell (PR-AUC = {fmt_dec(pr_auc, 3, 'de')})",
            "pr_base": f"Zufalls-Grundquote ({fmt_pct(base_rate*100, 1, 'de')} Käufer)",
            "pr_ann": f"Gleicher Punkt τ = 0,10:\nRecall = {fmt_pct(tpr_10*100, 1, 'de')},\nPrecision = {fmt_pct(prec_10*100, 1, 'de')}",
            "pr_ann_s": f"Gleiche Schwelle τ = 0,10:\nRecall = {fmt_pct(tpr_10*100, 1, 'de')}\nPrecision = {fmt_pct(prec_10*100, 1, 'de')} ({tp} / {calls_str} Anrufe)",
            "pr_x": "Recall / Sensitivität = TP / (TP + FN)",
            "pr_y": "Precision = TP / (TP + FP)",
            "pr_t": "2. Precision-Recall-Kurve: Zeigt echte Trefferdichte",
            "pr_ts": "Precision-Recall-Kurve (zeigt echte Trefferquote der Anrufe)",
        },
        "en": {
            "roc_lbl": f"Bank model without leakage (ROC-AUC = {fmt_dec(roc_auc, 3, 'en')})",
            "roc_lbl_s": f"Bank model (ROC-AUC = {fmt_dec(roc_auc, 3, 'en')})",
            "roc_rand": "Random guessing (ROC-AUC = 0.500)",
            "roc_ann": f"At τ = 0.10:\nFPR looks small ({fmt_pct(fpr_10*100, 1, 'en')}),\nyet that is {fp_str} false alarms!",
            "roc_ann_s": f"Threshold τ = 0.10:\nRecall = {fmt_pct(tpr_10*100, 1, 'en')}\nFPR = {fmt_pct(fpr_10*100, 1, 'en')} ({fp_str} false alarms!)",
            "roc_x": "False Positive Rate FPR = FP / (FP + TN)",
            "roc_y": "Sensitivity / Recall TPR = TP / (TP + FN)",
            "roc_t": "1. ROC Curve: Looks Very High at 88.7% Negatives",
            "roc_ts": "ROC Curve (12,357 Bank Test Customers, 88.7% Non-Buyers)",
            "pr_lbl": f"Same model (PR-AUC = {fmt_dec(pr_auc, 3, 'en')})",
            "pr_base": f"Random base rate ({fmt_pct(base_rate*100, 1, 'en')} buyers)",
            "pr_ann": f"Same point τ = 0.10:\nRecall = {fmt_pct(tpr_10*100, 1, 'en')},\nPrecision = {fmt_pct(prec_10*100, 1, 'en')}",
            "pr_ann_s": f"Same threshold τ = 0.10:\nRecall = {fmt_pct(tpr_10*100, 1, 'en')}\nPrecision = {fmt_pct(prec_10*100, 1, 'en')} ({tp} / {calls_str} calls)",
            "pr_x": "Recall / Sensitivity = TP / (TP + FN)",
            "pr_y": "Precision = TP / (TP + FP)",
            "pr_t": "2. Precision-Recall Curve: Shows True Hit Rate",
            "pr_ts": "Precision-Recall Curve (Shows True Hit Rate of Calls)",
        },
    }[lang]

    box_kw = dict(boxstyle="round,pad=0.30", facecolor="#12161c", linewidth=1.1)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.65), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    ax = axes[0]
    style_ax(ax)
    ax.fill_between(fpr, tpr, alpha=0.14, color=C_BLUE)
    ax.plot(fpr, tpr, color=C_BLUE, linewidth=2.6, label=L["roc_lbl"])
    ax.plot([0, 1], [0, 1], color="#8a94a0", linestyle="--", linewidth=1.3, label=L["roc_rand"])
    ax.scatter([fpr_10], [tpr_10], color=C_AMBER, s=75, zorder=7, edgecolor="#ffffff", linewidth=1.2)
    ax.annotate(L["roc_ann"], xy=(fpr_10, tpr_10), xytext=(0.33, 0.44),
                color=C_AMBER, fontsize=8.5, fontweight="bold",
                bbox=dict(**box_kw, edgecolor=C_AMBER),
                arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.2))
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.03)
    ax.set_xlabel(L["roc_x"], color=TEXT_MUTED, fontsize=9.3)
    ax.set_ylabel(L["roc_y"], color=TEXT_MUTED, fontsize=9.3)
    ax.set_title(L["roc_t"], color=TEXT_MAIN, fontsize=10.3, fontweight="bold", pad=9)
    style_legend(ax, loc="lower right", fontsize=8.2)

    ax2 = axes[1]
    style_ax(ax2)
    ax2.fill_between(rec, prec, alpha=0.14, color=C_TEAL)
    ax2.plot(rec, prec, color=C_TEAL, linewidth=2.6, label=L["pr_lbl"])
    ax2.axhline(base_rate, color="#8a94a0", linestyle="--", linewidth=1.3, label=L["pr_base"])
    ax2.scatter([tpr_10], [prec_10], color=C_AMBER, s=75, zorder=7, edgecolor="#ffffff", linewidth=1.2)
    ax2.annotate(L["pr_ann"], xy=(tpr_10, prec_10), xytext=(0.24, 0.72),
                 color=C_AMBER, fontsize=8.5, fontweight="bold",
                 bbox=dict(**box_kw, edgecolor=C_AMBER),
                 arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.2))
    ax2.set_xlim(-0.01, 1.01)
    ax2.set_ylim(0.0, 1.03)
    ax2.set_xlabel(L["pr_x"], color=TEXT_MUTED, fontsize=9.3)
    ax2.set_ylabel(L["pr_y"], color=TEXT_MUTED, fontsize=9.3)
    ax2.set_title(L["pr_t"], color=TEXT_MAIN, fontsize=10.3, fontweight="bold", pad=9)
    style_legend(ax2, loc="upper right", fontsize=8.2)

    plt.tight_layout(pad=1.2)
    fig.savefig(out_dir_for(lang) / "06-roc-vs-pr-kurve.png", facecolor=BG_OUTER)
    plt.close(fig)

    fig_r, ax_r = plt.subplots(figsize=(6.3, 4.7), dpi=160)
    fig_r.patch.set_facecolor(BG_OUTER)
    style_ax(ax_r)
    ax_r.fill_between(fpr, tpr, alpha=0.15, color=C_BLUE)
    ax_r.plot(fpr, tpr, color=C_BLUE, linewidth=2.8, label=L["roc_lbl_s"])
    ax_r.plot([0, 1], [0, 1], color="#8a94a0", linestyle="--", linewidth=1.3, label=L["roc_rand"])
    ax_r.scatter([fpr_10], [tpr_10], color=C_AMBER, s=85, zorder=7, edgecolor="#ffffff", linewidth=1.3)
    ax_r.annotate(L["roc_ann_s"], xy=(fpr_10, tpr_10), xytext=(0.31, 0.42),
                  color=C_AMBER, fontsize=8.9, fontweight="bold",
                  bbox=dict(**box_kw, edgecolor=C_AMBER),
                  arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.3))
    ax_r.set_xlim(-0.01, 1.01)
    ax_r.set_ylim(-0.01, 1.03)
    ax_r.set_xlabel(L["roc_x"], color=TEXT_MUTED, fontsize=9.6)
    ax_r.set_ylabel(L["roc_y"], color=TEXT_MUTED, fontsize=9.6)
    ax_r.set_title(L["roc_ts"], color=TEXT_MAIN, fontsize=10.2, fontweight="bold", pad=9)
    style_legend(ax_r, loc="lower right", fontsize=8.5)
    plt.tight_layout(pad=1.05)
    fig_r.savefig(out_dir_for(lang) / "06-roc-kurve-einzeln.png", facecolor=BG_OUTER)
    plt.close(fig_r)

    fig_p, ax_p = plt.subplots(figsize=(6.3, 4.7), dpi=160)
    fig_p.patch.set_facecolor(BG_OUTER)
    style_ax(ax_p)
    ax_p.fill_between(rec, prec, alpha=0.15, color=C_TEAL)
    ax_p.plot(rec, prec, color=C_TEAL, linewidth=2.8, label=L["pr_lbl"])
    ax_p.axhline(base_rate, color="#8a94a0", linestyle="--", linewidth=1.3, label=L["pr_base"])
    ax_p.scatter([tpr_10], [prec_10], color=C_AMBER, s=85, zorder=7, edgecolor="#ffffff", linewidth=1.3)
    ax_p.annotate(L["pr_ann_s"], xy=(tpr_10, prec_10), xytext=(0.33, 0.72),
                  color=C_AMBER, fontsize=8.9, fontweight="bold",
                  bbox=dict(**box_kw, edgecolor=C_AMBER),
                  arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.3))
    ax_p.set_xlim(-0.01, 1.01)
    ax_p.set_ylim(0.0, 1.03)
    ax_p.set_xlabel(L["pr_x"], color=TEXT_MUTED, fontsize=9.6)
    ax_p.set_ylabel(L["pr_y"], color=TEXT_MUTED, fontsize=9.6)
    ax_p.set_title(L["pr_ts"], color=TEXT_MAIN, fontsize=10.2, fontweight="bold", pad=9)
    style_legend(ax_p, loc="upper right", fontsize=8.5)
    plt.tight_layout(pad=1.05)
    fig_p.savefig(out_dir_for(lang) / "06-pr-kurve-einzeln.png", facecolor=BG_OUTER)
    plt.close(fig_p)


def build_bank_leakage_and_drift(clean_pair, leak_pair, chr_pair, lang: str) -> None:
    L = {
        "de": {
            "scenarios": [
                "1. Mit Spalte 'duration'\n(Target Leakage: Anrufdauer\nerst NACH Gespräch bekannt!)",
                "2. Ohne 'duration'\n(Sauberer Zufalls-Split:\ngleiche Marktphase)",
                "3. Ohne 'duration'\n(Zeitlicher Split 2008/09 → 2010:\nZinssturz / Concept Drift!)",
            ],
            "roc_lbl": "ROC-AUC (0,50 = Zufall)",
            "pr_lbl": "PR-AUC (Grundquote: 0,113 bzw. 0,246)",
            "b0": "Scheingenauigkeit (Leakage)!\nIm Live-Einsatz unbrauchbar",
            "b1": "Reale Modellgüte\nvor dem Telefonat",
            "b2": "Euribor fällt 4,69 % → 1,14 %\nRetraining nötig!",
            "ylabel": "Bewertungsmetrik (0,00 bis 1,00)",
            "title": "Direktmarketing-Detektivfall: Wie Data Leakage schönt und Finanzkrisen-Drift einbricht",
        },
        "en": {
            "scenarios": [
                "1. With 'duration' column\n(Target Leakage: call length\nonly known AFTER the call!)",
                "2. Without 'duration'\n(Clean random split:\nsame market regime)",
                "3. Without 'duration'\n(Temporal split 2008/09 → 2010:\nrate drop / Concept Drift!)",
            ],
            "roc_lbl": "ROC-AUC (0.50 = random)",
            "pr_lbl": "PR-AUC (base rate: 0.113 or 0.246)",
            "b0": "Mirage accuracy (Leakage)!\nUnusable in live deployment",
            "b1": "True model quality\nbefore placing the call",
            "b2": "Euribor drops 4.69% → 1.14%\nRetraining required!",
            "ylabel": "Evaluation Metric (0.00 to 1.00)",
            "title": "Direct Marketing Case: How Data Leakage Inflates and Crisis Drift Collapses Scores",
        },
    }[lang]

    rocs = [roc_auc_score(*leak_pair), roc_auc_score(*clean_pair), roc_auc_score(*chr_pair)]
    prs = [average_precision_score(*leak_pair), average_precision_score(*clean_pair), average_precision_score(*chr_pair)]

    fig, ax = plt.subplots(figsize=(9.2, 4.6), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)
    style_ax(ax)

    x = np.arange(len(L["scenarios"]))
    w = 0.33
    b1 = ax.bar(x - w / 2, rocs, width=w, color=C_BLUE, edgecolor="#101419", label=L["roc_lbl"])
    b2 = ax.bar(x + w / 2, prs, width=w, color=C_TEAL, edgecolor="#101419", label=L["pr_lbl"])

    ax.axhline(0.50, color="#8a94a0", linestyle=":", linewidth=1.2)
    for bar, val in list(zip(b1, rocs)) + list(zip(b2, prs)):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.018, fmt_dec(val, 3, lang),
                ha="center", va="bottom", color=TEXT_MAIN, fontsize=9.2, fontweight="bold")

    box_kw = dict(boxstyle="round,pad=0.30", facecolor="#12161c", linewidth=1.3)
    ax.text(0, 1.115, L["b0"], ha="center", va="center", color=C_WARN, fontsize=8.5, fontweight="bold",
            bbox=dict(**box_kw, edgecolor=C_WARN))
    ax.text(1, 1.115, L["b1"], ha="center", va="center", color=C_TEAL, fontsize=8.5, fontweight="bold",
            bbox=dict(**box_kw, edgecolor=C_TEAL))
    ax.text(2, 1.115, L["b2"], ha="center", va="center", color=C_AMBER, fontsize=8.5, fontweight="bold",
            bbox=dict(**box_kw, edgecolor=C_AMBER))

    ax.set_xticks(x)
    ax.set_xticklabels(L["scenarios"], color=TEXT_MAIN, fontsize=8.8)
    ax.set_ylim(0.0, 1.24)
    ax.set_ylabel(L["ylabel"], color=TEXT_MUTED, fontsize=9.4)
    ax.set_title(L["title"], color=TEXT_MAIN, fontsize=10.5, fontweight="bold", pad=26)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.105), ncol=2,
                    frameon=True, fontsize=8.3, columnspacing=1.6)
    leg.get_frame().set_facecolor("#12161c")
    leg.get_frame().set_edgecolor("#334050")
    for t in leg.get_texts():
        t.set_color(TEXT_MAIN)

    plt.tight_layout(pad=1.1)
    fig.savefig(out_dir_for(lang) / "06-bank-leakage-und-drift.png", facecolor=BG_OUTER)
    plt.close(fig)


def build_bank_profit_curve(clean_pair, lang: str) -> None:
    y_te, probs = clean_pair
    call_cost = 8.0
    deposit_margin = 80.0

    thrs = np.linspace(0.0, 0.80, 161)
    profits = []
    for t in thrs:
        preds = (probs >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, preds).ravel()
        profits.append((tp * (deposit_margin - call_cost) - fp * call_cost) / 1000.0)
    profits = np.array(profits)

    best_idx = int(np.argmax(profits))
    t_best, p_best = thrs[best_idx], profits[best_idx]
    calls_best = int((probs >= t_best).sum())
    tp_best = int(((probs >= t_best) & (y_te == 1)).sum())
    p_all = profits[0]
    idx_50 = int(np.argmin(np.abs(thrs - 0.50)))
    p_50 = profits[idx_50]
    if lang == "de":
        print(f"Bank Profit Curve: t_best={t_best:.3f}, calls={calls_best}, tp={tp_best}, p_best={p_best*1000:.0f} EUR, p_50={p_50*1000:.0f} EUR, p_all={p_all*1000:.0f} EUR")

    p_best_s = fmt_int(p_best * 1000, lang)
    calls_best_s = fmt_int(calls_best, lang)
    p_50_s = fmt_int(p_50 * 1000, lang)
    p_all_s = fmt_int(p_all * 1000, lang)

    L = {
        "de": {
            "dummy": "Mehrheits-Dummy (0 Anrufe, 88,7 % Accuracy!) → 0 € Gewinn",
            "curve": "Kampagnengewinn (8 € Kosten je Anruf, 80 € Ertrag je Abschluß)",
            "ann_best": f"Kostenoptimum τ* = {fmt_dec(t_best, 3, 'de')} (nahe 8 € / 80 € = 0,10):\n+{p_best_s} € Gewinn ({calls_best_s} gezielte Anrufe)",
            "ann_50": f"Standardschwelle τ = 0,50:\nnur +{p_50_s} € (verschenkt > 31.000 €!)",
            "ann_all": f"Alle 12.357 blind anrufen:\nnur +{p_all_s} €",
            "xlabel": "Entscheidungsschwellenwert τ (Kunde anrufen ab geschätzter Abschlußchance p ≥ τ)",
            "ylabel": "Kampagnengewinn auf Testset (Tausend €)",
            "title": "Vom Wahrscheinlichkeits-Score zur Geschäftsentscheidung: Gewinnkurve auf 12.357 Kunden",
        },
        "en": {
            "dummy": "Majority dummy (0 calls, 88.7% accuracy!) → €0 profit",
            "curve": "Campaign profit (€8 cost per call, €80 revenue per contract)",
            "ann_best": f"Cost optimum τ* = {fmt_dec(t_best, 3, 'en')} (near €8 / €80 = 0.10):\n+€{p_best_s} profit ({calls_best_s} targeted calls)",
            "ann_50": f"Default threshold τ = 0.50:\nonly +€{p_50_s} (leaves > €31,000 on the table!)",
            "ann_all": f"Call all 12,357 blindly:\nonly +€{p_all_s}",
            "xlabel": "Decision threshold τ (call customer if predicted subscription probability p ≥ τ)",
            "ylabel": "Test Set Campaign Profit (Thousands €)",
            "title": "From Probability Score to Business Decision: Profit Curve on 12,357 Customers",
        },
    }[lang]

    fig, ax = plt.subplots(figsize=(8.6, 4.55), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)
    style_ax(ax)

    ax.axhline(0.0, color="#8a94a0", linestyle="--", linewidth=1.3, label=L["dummy"])
    ax.plot(thrs, profits, color=C_TEAL, linewidth=2.7, label=L["curve"])
    ax.fill_between(thrs, 0, profits, where=(profits >= 0), color=C_TEAL, alpha=0.13)
    ax.scatter([0.0, t_best, 0.50], [p_all, p_best, p_50],
               color=[C_AMBER, C_TEAL, C_WARN], s=82, zorder=7, edgecolor="#ffffff", linewidth=1.2)

    box_kw = dict(boxstyle="round,pad=0.30", facecolor="#12161c", linewidth=1.1)
    ax.annotate(L["ann_best"], xy=(t_best, p_best), xytext=(0.24, 52.5),
                color=C_TEAL, fontsize=8.7, fontweight="bold",
                bbox=dict(**box_kw, edgecolor=C_TEAL),
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3))
    ax.annotate(L["ann_50"], xy=(0.50, p_50), xytext=(0.43, 36.5),
                color=C_WARN, fontsize=8.6, fontweight="bold",
                bbox=dict(**box_kw, edgecolor=C_WARN),
                arrowprops=dict(arrowstyle="->", color=C_WARN, lw=1.2))
    ax.annotate(L["ann_all"], xy=(0.0, p_all), xytext=(0.04, 24.5),
                color=C_AMBER, fontsize=8.4, fontweight="bold",
                bbox=dict(**box_kw, edgecolor=C_AMBER),
                arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.2))

    ax.set_xlim(-0.02, 0.80)
    ax.set_ylim(-5, 63)
    ax.set_xlabel(L["xlabel"], color=TEXT_MUTED, fontsize=9.3)
    ax.set_ylabel(L["ylabel"], color=TEXT_MUTED, fontsize=9.4)
    ax.set_title(L["title"], color=TEXT_MAIN, fontsize=10.4, fontweight="bold", pad=9)
    style_legend(ax, loc="lower right", fontsize=8.2)

    plt.tight_layout(pad=1.1)
    fig.savefig(out_dir_for(lang) / "06-bank-gewinnkurve.png", facecolor=BG_OUTER)
    plt.close(fig)


def build_aws_shaded_architecture(lang: str) -> None:
    import matplotlib.image as mpimg
    from matplotlib.patches import FancyBboxPatch

    src_path = ROOT / "research" / "extracted" / "vl06" / "v06_image10.png"
    if not src_path.exists():
        src_path = FIG_DIR / "06-orig-aws-referenzarchitektur.png"
    img = mpimg.imread(src_path)
    h, w = img.shape[:2]

    labels = {
        "de": [
            "1. Echtzeit-Schnittstelle & Steuerung",
            "2. Modell-Inferenz & Modell-/Datenspeicher",
            "3. Laufende Protokollierung & Drift-Monitoring",
        ],
        "en": [
            "1. Real-Time API & Orchestration",
            "2. Model Inference & Model/Data Storage",
            "3. Continuous Logging & Drift Monitoring",
        ],
    }[lang]

    fig, ax = plt.subplots(figsize=(10.2, 6.25), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")
    ax.imshow(img, extent=[0, w, h, 0], zorder=3)

    zones = [
        (0.015 * w, 0.18 * h, 0.415 * w, 0.30 * h, "#2c5f76", (0.17, 0.37, 0.46, 0.065),
         labels[0], 0.025 * w, 0.165 * h),
        (0.470 * w, 0.02 * h, 0.510 * w, 0.620 * h, "#2c7a6b", (0.17, 0.48, 0.42, 0.065),
         labels[1], 0.480 * w, 0.012 * h),
        (0.275 * w, 0.695 * h, 0.708 * w, 0.292 * h, "#b8732a", (0.72, 0.45, 0.16, 0.070),
         labels[2], 0.285 * w, 0.686 * h),
    ]
    for zx, zy, zw, zh, ecol, fcol, lbl, lx, ly in zones:
        tint = FancyBboxPatch((zx, zy), zw, zh, boxstyle="round,pad=0.0,rounding_size=12",
                              facecolor=fcol, edgecolor="none", zorder=1)
        ax.add_patch(tint)
        border = FancyBboxPatch((zx, zy), zw, zh, boxstyle="round,pad=0.0,rounding_size=12",
                                facecolor="none", edgecolor=ecol, linewidth=2.1, zorder=5)
        ax.add_patch(border)
        ax.text(lx, ly, lbl, color="#ffffff", fontsize=9.2, fontweight="bold",
                ha="left", va="bottom", zorder=6,
                bbox=dict(boxstyle="round,pad=0.26", facecolor=ecol, edgecolor=ecol, lw=1.0))

    ax.set_xlim(0, w)
    ax.set_ylim(h * 1.01, -0.055 * h)
    ax.axis("off")
    plt.tight_layout(pad=0.25)
    fig.savefig(out_dir_for(lang) / "06-aws-referenzarchitektur-annotiert.png", facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lecture 06 figures.")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]

    kh_data = _prepare_krankenhaus()
    clean_p, leak_p, chr_p = _prepare_bank_models()

    for lang in langs:
        build_bias_variance_curve(lang)
        build_krankenhaus_confusion_and_threshold(kh_data, lang)
        build_roc_vs_pr_curves(clean_p, lang)
        build_bank_leakage_and_drift(clean_p, leak_p, chr_p, lang)
        build_bank_profit_curve(clean_p, lang)
        build_aws_shaded_architecture(lang)
        print(f"Generated all 8 figures for Lecture 06 ({lang}) into {out_dir_for(lang)}")


if __name__ == "__main__":
    main()
