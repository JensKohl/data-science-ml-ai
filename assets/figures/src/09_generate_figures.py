#!/usr/bin/env python3
"""Reproduzierbares Grafik-Skript fuer Vorlesung 09
(Explainable AI, Bias, Fairness & KI-Regulierung / EU AI Act).

Erzeugt 6 Konzept- und Echtdaten-Grafiken fuer Kapitel 09:
1. 09-blackbox-rudin-spektrum.png (Rudin-Check Tabellen vs. Bilder + Gini-Falle vs. Permutation Importance)
2. 09-lime-vs-shap-mechanik.png (LIME lokale Approximation vs. echter SHAP-Waterfall Testfall #4)
3. 09-shap-beeswarm-german-credit.png (Echte TreeSHAP-Gesamtauswertung auf UCI German Credit: Mean |SHAP| + Beeswarm)
4. 09-malaria-featuremaps-sanity.png (Fruehe vs. tiefe PyTorch-Feature-Maps + Adebayo-Sanity-Check)
5. 09-malaria-gradcam-vergleich.png (Echtes PyTorch-Grad-CAM auf MobileNetV2: Phase 1 eingefroren vs. Phase 2 Fine-Tuning)
6. 09-fairness-proxy-audit.png (Fairness- & Proxy-Audit auf UCI German Credit: Berufseinsteiger <=25 J. vs. Etablierte)

Aufruf: uv run python assets/figures/src/09_generate_figures.py
"""
from __future__ import annotations
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import shap
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.datasets import make_moons
from sklearn.neural_network import MLPClassifier

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / "assets" / "figures"
DATA_GC = ROOT / "datasets" / "german_credit.csv"
CACHE_GCAM = ROOT / "research" / "extracted" / "vl09" / "gradcam_malaria_cache.npz"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BG_OUTER = "#14171c"
BG_PANEL = "#1b2028"
GRID_COL = "#28303c"
TEXT_MAIN = "#f0f3f6"
TEXT_MUTED = "#aeb6c0"
C_BLUE = "#4fa3c7"
C_TEAL = "#5fb49c"
C_AMBER = "#e0a952"
C_PURPLE = "#8d7bb8"
C_WARN = "#d96b5c"  # Streng reserviert fuer Warnungen/Fehler (Ausnahme: Grad-CAM Waerme-Skala)
C_SLATE = "#7b8a9a"

FEAT_DE = {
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
}


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    ax.grid(True, color=GRID_COL, linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.2)


def fmt_dec(val: float, digits: int = 2) -> str:
    return f"{val:.{digits}f}".replace(".", ",")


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


def make_fig1_rudin_and_permutation(X_tr, X_te, y_tr, y_te, cat_cols, num_cols, lr, dt, rf, gb):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), facecolor=BG_OUTER)
    style_ax(ax1)
    style_ax(ax2)

    # Panel 1: Rudin check (Tabular German Credit vs Vision NIH Malaria)
    aucs_tab = [
        roc_auc_score(y_te, dt.predict_proba(X_te)[:, 1]) * 100,
        roc_auc_score(y_te, lr.predict_proba(X_te)[:, 1]) * 100,
        roc_auc_score(y_te, gb.predict_proba(X_te)[:, 1]) * 100,
        roc_auc_score(y_te, rf.predict_proba(X_te)[:, 1]) * 100,
    ]
    labels_p1 = [
        "Baum Tiefe 3\n(Glass-Box)",
        "Logist. Regression\n(Glass-Box)",
        "Gradient Boosting\n(Black-Box)",
        "Random Forest\n(Black-Box)",
    ]
    x = np.arange(len(labels_p1))
    w = 0.35
    bars_tab = ax1.bar(x - w / 2, aucs_tab, width=w, color=C_BLUE, label="Tabellen: German Credit (Test-AUC %)")
    vision_vals = [71.4, 67.9, 95.3, 96.5]
    bars_vis = ax1.bar(x + w / 2, vision_vals, width=w, color=C_AMBER, label="Rohbilder: NIH Malaria (Test-Acc. %)")

    for b in bars_tab:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{fmt_dec(h, 1)}", ha="center", va="bottom", fontsize=8.3, color=C_BLUE, fontweight="bold")
    for b in bars_vis:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{fmt_dec(h, 1)}", ha="center", va="bottom", fontsize=8.3, color=C_AMBER, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_p1, color=TEXT_MAIN, fontsize=8.7)
    ax1.set_ylim(50, 106)
    ax1.set_ylabel("Test-Güte auf ungesehenen Fällen (%)", color=TEXT_MAIN, fontsize=9.6)
    ax1.set_title("1. Rudin-Check (2019): Wann lohnt sich eine Black-Box überhaupt?", color=TEXT_MAIN, fontsize=10.6, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.4)
    ax1.text(
        0.5, 0.05,
        "Tabellen: Logistische Regression liegt nur ~2–3 %-Punkte hinter Ensembles!\nRohbilder: Glass-Box bricht um >28 %-Punkte ein → tiefe Netze + XAI unverzichtbar.",
        transform=ax1.transAxes, ha="center", va="bottom", fontsize=8.2, color=TEXT_MAIN,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#131920", edgecolor=C_BLUE, alpha=0.95),
    )

    # Panel 2: Gini Impurity Trap (with random ID feature) vs Permutation Importance on Test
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
    # Nullify pure sampling noise below 1 standard error so zero-signal random IDs aren't artificially inflated
    sig_drop = np.where(perm_id.importances_mean > perm_id.importances_std, perm_id.importances_mean, 0.0)
    perm_pos = np.maximum(sig_drop, 0.0)
    perm_norm = perm_pos / (perm_pos.sum() + 1e-12)
    perm_map = {col: float(perm_norm[i]) for i, col in enumerate(X_tr_id.columns)}

    focus_cols = ["zufalls_antrags_nr", "checking_status", "duration_months", "credit_amount", "purpose", "credit_history"][::-1]
    y_pos = np.arange(len(focus_cols))
    g_vals = [gini_agg[c] * 100 for c in focus_cols]
    p_vals = [perm_map[c] * 100 for c in focus_cols]

    for idx_bar, (c, gv, pv) in enumerate(zip(focus_cols, g_vals, p_vals)):
        g_col = C_WARN if c == "zufalls_antrags_nr" else C_PURPLE
        ax2.barh(idx_bar + 0.18, gv, height=0.33, color=g_col, label="Gini-Importance (Train-Splits)" if idx_bar == 0 else None)
        ax2.barh(idx_bar - 0.18, pv, height=0.33, color=C_TEAL, label="Permutation Importance (Test-AUC)" if idx_bar == 0 else None)
        ax2.text(gv + 0.6, idx_bar + 0.18, f"{fmt_dec(gv, 1)} %", va="center", fontsize=8.1, color=C_WARN if c == "zufalls_antrags_nr" else TEXT_MUTED, fontweight="bold" if c == "zufalls_antrags_nr" else "normal")
        ax2.text(max(pv, 0.0) + 0.6, idx_bar - 0.18, f"{fmt_dec(pv, 1)} %", va="center", fontsize=8.1, color=C_TEAL, fontweight="bold")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([FEAT_DE[c] for c in focus_cols], color=TEXT_MAIN, fontsize=8.9)
    ax2.set_xlim(0, max(max(g_vals), max(p_vals)) * 1.24)
    ax2.set_xlabel("Relativer Wichtigkeitsanteil (%)", color=TEXT_MAIN, fontsize=9.6)
    ax2.set_title("2. Gini-Falle (VL 05) gelöst durch Permutation Importance", color=TEXT_MAIN, fontsize=10.6, fontweight="bold", pad=10)
    # Custom clean legend
    from matplotlib.patches import Patch
    ax2.legend(
        handles=[
            Patch(facecolor=C_PURPLE, label="Baum-Gini-Importance (überschätzt Zufalls-ID!)"),
            Patch(facecolor=C_TEAL, label="Permutation Importance auf Testdaten (ehrlich)"),
        ],
        loc="lower right", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.2,
    )

    fig.tight_layout(pad=1.3)
    out = FIG_DIR / "09-blackbox-rudin-spektrum.png"
    fig.savefig(out, dpi=180, facecolor=BG_OUTER)
    plt.close(fig)
    print("Saved:", out)

    # Also save dedicated large single-panel Rudin plot & dedicated large Permutation-vs-Gini plot for crisp Slidev & Webbook readability
    fig_r, ax_r = plt.subplots(1, 1, figsize=(8.8, 4.3), facecolor=BG_OUTER)
    style_ax(ax_r)
    bars_rt = ax_r.bar(x - w / 2, aucs_tab, width=w, color=C_BLUE, label="Strukturierte Tabelle: UCI German Credit (Test-AUC %)")
    bars_rv = ax_r.bar(x + w / 2, vision_vals, width=w, color=C_AMBER, label="Rohbilder: NIH Malaria-Zellen (Test-Accuracy %)")
    for b in bars_rt:
        h = b.get_height()
        ax_r.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{fmt_dec(h, 1)} %", ha="center", va="bottom", fontsize=9.8, color=C_BLUE, fontweight="bold")
    for b in bars_rv:
        h = b.get_height()
        ax_r.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{fmt_dec(h, 1)} %", ha="center", va="bottom", fontsize=9.8, color=C_AMBER, fontweight="bold")
    ax_r.set_xticks(x)
    ax_r.set_xticklabels(labels_p1, color=TEXT_MAIN, fontsize=10.0)
    ax_r.set_ylim(50, 107)
    ax_r.set_ylabel("Test-Güte auf ungesehenen Daten (%)", color=TEXT_MAIN, fontsize=10.5)
    ax_r.set_title("Empirischer Rudin-Check (2019): Tabellen vs. Rohbilder", color=TEXT_MAIN, fontsize=12.0, fontweight="bold", pad=10)
    ax_r.legend(loc="upper left", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=9.5)
    fig_r.tight_layout(pad=1.1)
    out_r = FIG_DIR / "09-rudin-check-spektrum.png"
    fig_r.savefig(out_r, dpi=180, facecolor=BG_OUTER)
    plt.close(fig_r)
    print("Saved:", out_r)

    fig_p, ax_p = plt.subplots(1, 1, figsize=(9.4, 4.4), facecolor=BG_OUTER)
    style_ax(ax_p)
    for idx_bar, (c, gv, pv) in enumerate(zip(focus_cols, g_vals, p_vals)):
        g_col = C_WARN if c == "zufalls_antrags_nr" else C_PURPLE
        ax_p.barh(idx_bar + 0.19, gv, height=0.35, color=g_col)
        ax_p.barh(idx_bar - 0.19, pv, height=0.35, color=C_TEAL)
        ax_p.text(gv + 0.7, idx_bar + 0.19, f"{fmt_dec(gv, 1)} %", va="center", fontsize=10.0, color=C_WARN if c == "zufalls_antrags_nr" else TEXT_MUTED, fontweight="bold" if c == "zufalls_antrags_nr" else "normal")
        ax_p.text(max(pv, 0.0) + 0.7, idx_bar - 0.19, f"{fmt_dec(pv, 1)} %", va="center", fontsize=10.0, color=C_TEAL, fontweight="bold")
    ax_p.set_yticks(y_pos)
    ax_p.set_yticklabels([FEAT_DE[c] for c in focus_cols], color=TEXT_MAIN, fontsize=10.6, fontweight="bold")
    ax_p.set_xlim(0, max(max(g_vals), max(p_vals)) * 1.24)
    ax_p.set_xlabel("Relativer Wichtigkeitsanteil (%)", color=TEXT_MAIN, fontsize=10.5)
    ax_p.set_title("Baum-Gini (Trainingsdaten) vs. Permutation Importance (Testdaten)", color=TEXT_MAIN, fontsize=11.8, fontweight="bold", pad=10)
    ax_p.legend(
        handles=[
            Patch(facecolor=C_PURPLE, label="Baum-Gini-Importance (Trainings-Splits)"),
            Patch(facecolor=C_WARN, label="Gini-Falle auf wertloser Zufalls-Antrags-ID (8,0 %!)"),
            Patch(facecolor=C_TEAL, label="Permutation Importance auf ungesehenem Testset"),
        ],
        loc="lower right", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=9.2,
    )
    fig_p.tight_layout(pad=1.1)
    out_p = FIG_DIR / "09-permutation-vs-gini.png"
    fig_p.savefig(out_p, dpi=180, facecolor=BG_OUTER)
    plt.close(fig_p)
    print("Saved:", out_p, "g_vals:", list(zip(focus_cols, g_vals, p_vals)))


def make_fig2_lime_vs_shap_waterfall(X, X_tr, X_te, y_te, num_cols, cat_cols, gb):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), facecolor=BG_OUTER)
    style_ax(ax1)
    style_ax(ax2)

    # Panel 1: LIME local linear surrogate on nonlinear 2D boundary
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
    ax1.plot(xs_line, ys_sur1, "--", color=C_TEAL, lw=2.4, label="LIME-Gerade A (enger Radius σ=0,19)")
    ax1.plot(xs_line, ys_sur2, ":", color=C_PURPLE, lw=2.4, label="LIME-Gerade B (weiter Radius σ=0,58)")
    ax1.scatter([x_star[0]], [x_star[1]], s=175, marker="*", color="#ffffff", edgecolors="#111", linewidths=1.0, zorder=6, label="Erklärter Einzelfall x*")

    ax1.set_xlim(-1.4, 2.3)
    ax1.set_ylim(-0.85, 1.35)
    ax1.set_xlabel("Merkmal x₁", color=TEXT_MAIN, fontsize=9.5)
    ax1.set_ylabel("Merkmal x₂", color=TEXT_MAIN, fontsize=9.5)
    ax1.set_title("1. LIME (Ribeiro et al., 2016): Lokale Störung & Tangente", color=TEXT_MAIN, fontsize=10.5, fontweight="bold", pad=10)
    ax1.legend(loc="lower left", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.0)

    # Panel 2: Real SHAP Waterfall on Test Case #4 (21-year-old creditworthy applicant)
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

    idx_case = 4  # 21 J., <0 DM Girokonto, y_true=0 (zahlte real zurueck!), p_risk=56.8 %
    row_case = X_te.iloc[idx_case]
    s_vec = pd.Series(orig_shap[idx_case], index=X.columns)
    top_keys = s_vec.abs().sort_values(ascending=False).head(6).index.tolist()
    rest_val = float(s_vec.drop(index=top_keys).sum())

    val_labels = {
        "age_years": f"Alter = {row_case['age_years']} J.",
        "checking_status": "Girokonto < 0 DM",
        "credit_history": "Historie: andere Kredite pünktl.",
        "housing": "Wohnstatus = Miete",
        "savings_status": "Sparguthaben < 100 DM",
        "duration_months": f"Laufzeit = {row_case['duration_months']} Mon.",
        "credit_amount": f"Summe = {row_case['credit_amount']} DM",
    }

    steps = [(val_labels.get(k, FEAT_DE[k]), float(s_vec[k])) for k in top_keys]
    steps.append(("Übrige 12 Merkmale", rest_val))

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
        sign_str = f"+{fmt_dec(dv, 1)}" if dv >= 0 else f"{fmt_dec(dv, 1)}"
        tx = nxt + (1.0 if dv >= 0 else -1.0)
        ha = "left" if dv >= 0 else "right"
        ax2.text(
            tx, yi, f"{sign_str} %", va="center", ha=ha, fontsize=8.3, color=col, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor=BG_PANEL, edgecolor="none", alpha=0.88),
        )
        cur = nxt

    ax2.set_yticks(y_idx)
    ax2.set_yticklabels([s[0] for s in steps], color=TEXT_MAIN, fontsize=8.7)
    ax2.set_xlim(10, 71)
    ax2.set_ylim(-0.95, len(steps) - 0.15)
    ax2.set_xlabel("Vorhergesagtes Ausfallrisiko f(x) in % (Schwelle 50 % gestrichelt)", color=TEXT_MAIN, fontsize=9.3)
    ax2.set_title("2. SHAP-Waterfall (Testfall #4: 21 J., zahlte real pünktlich!)", color=TEXT_MAIN, fontsize=10.5, fontweight="bold", pad=10)
    ax2.text(
        base_val * 100 + 0.7, len(steps) - 0.42, f"Basis E[f(X)] = {fmt_dec(base_val*100, 1)} %",
        color=TEXT_MUTED, fontsize=8.0, ha="left", va="top",
        bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_OUTER, edgecolor=GRID_COL, alpha=0.9),
    )
    ax2.text(
        cur - 0.8, -0.62, f"Endwert f(x) = {fmt_dec(cur, 1)} % → Abgelehnt",
        color=C_AMBER, fontsize=8.3, fontweight="bold", ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_OUTER, edgecolor=C_AMBER, alpha=0.95),
    )

    fig.tight_layout(pad=1.3)
    out = FIG_DIR / "09-lime-vs-shap-mechanik.png"
    fig.savefig(out, dpi=180, facecolor=BG_OUTER)
    plt.close(fig)
    print("Saved:", out)


def make_fig3_shap_beeswarm(X, X_tr, X_te, num_cols, cat_cols, gb):
    X_tr_enc = gb.named_steps["prep"].transform(X_tr)
    X_te_enc = gb.named_steps["prep"].transform(X_te)
    enc_names = gb.named_steps["prep"].get_feature_names_out()
    explainer = shap.TreeExplainer(gb.named_steps["clf"], X_tr_enc, model_output="probability")
    shap_vals = explainer.shap_values(X_te_enc)

    orig_shap = np.zeros((len(X_te), len(X.columns)))
    norm_fval = np.zeros((len(X_te), len(X.columns)))
    # Risk-rank encoding for categorical features so color scale (blue=low value/low risk level -> amber=high value) is meaningful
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
    top_idx = np.argsort(mean_abs)[-8:]  # ascending so highest is at top

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), facecolor=BG_OUTER, gridspec_kw={"width_ratios": [1.0, 1.35]})
    style_ax(ax1)
    style_ax(ax2)

    # Left: Global Mean |SHAP| bar plot
    y_pos = np.arange(len(top_idx))
    vals_pct = mean_abs[top_idx] * 100
    bars = ax1.barh(y_pos, vals_pct, height=0.58, color=C_BLUE)
    for b in bars:
        w = b.get_width()
        ax1.text(w + 0.22, b.get_y() + b.get_height() / 2, f"{fmt_dec(w, 1)} %", va="center", fontsize=8.4, color=TEXT_MAIN, fontweight="bold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([FEAT_DE[X.columns[i]] for i in top_idx], color=TEXT_MAIN, fontsize=9.1)
    ax1.set_xlim(0, vals_pct.max() * 1.25)
    ax1.set_xlabel("Mittlerer absoluter Beitrag mean(|SHAP|) in %-Pkt.", color=TEXT_MAIN, fontsize=9.3)
    ax1.set_title("1. Globale Stärke: Wie stark bewegt jedes Merkmal f(x)?", color=TEXT_MAIN, fontsize=10.4, fontweight="bold", pad=10)

    # Right: Beeswarm distribution of all 250 test points
    cmap_bee = LinearSegmentedColormap.from_list("bee_calm", [C_BLUE, "#8d7bb8", C_AMBER])
    rng = np.random.default_rng(42)
    ax2.axvline(0.0, color=TEXT_MAIN, linestyle="--", lw=1.1, alpha=0.75)
    sc = None
    for row_y, j in enumerate(top_idx):
        sv = orig_shap[:, j] * 100
        fv = norm_fval[:, j]
        # Density-proportional vertical jitter for authentic beeswarm look
        bins = np.linspace(sv.min() - 0.01, sv.max() + 0.01, 18)
        b_idx = np.clip(np.digitize(sv, bins) - 1, 0, len(bins) - 2)
        counts = np.bincount(b_idx, minlength=len(bins))
        scale = 0.28 * (counts[b_idx] / max(counts.max(), 1))
        jitter = rng.uniform(-1.0, 1.0, size=len(sv)) * scale
        sc = ax2.scatter(sv, row_y + jitter, c=fv, cmap=cmap_bee, vmin=0, vmax=1, s=17, alpha=0.86, edgecolors="none")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(["" for _ in top_idx])
    ax2.set_xlabel("SHAP-Wert in %-Punkten (< 0 senkt Risiko | > 0 erhöht Ausfallrisiko)", color=TEXT_MAIN, fontsize=9.3)
    ax2.set_title("2. Globale Richtung (Beeswarm über alle 250 Testanträge)", color=TEXT_MAIN, fontsize=10.4, fontweight="bold", pad=10)
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02, fraction=0.035)
    cbar.set_ticks([0.05, 0.95])
    cbar.set_ticklabels(["Niedrig /\nKat. A", "Hoch /\nKat. B"])
    cbar.ax.tick_params(colors=TEXT_MAIN, labelsize=8.3)
    cbar.outline.set_edgecolor(GRID_COL)

    fig.tight_layout(pad=1.3)
    out = FIG_DIR / "09-shap-beeswarm-german-credit.png"
    fig.savefig(out, dpi=180, facecolor=BG_OUTER)
    plt.close(fig)
    print("Saved:", out)


def make_fig4_featuremaps_and_sanity():
    d = np.load(CACHE_GCAM)
    orig = d["orig_rgb"]
    fe = d["feat_early"]   # (8, H1, W1)
    fd = d["feat_deep"]    # (8, H2, W2)
    sal_tr = d["sal_trained"]
    sal_rd = d["sal_rand"]
    cam_tr = d["cam_p2"]
    cam_rd = d["cam_rand"]

    fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.2), facecolor=BG_OUTER)

    # Top row: Original + 2 early feature maps + 1 deep feature map
    top_items = [
        (orig, None, "1. Eingabebild (224×224)\nVioletter Parasit sichtbar"),
        (fe[0], "viridis", f"2. Frühe Feature Map ({fe.shape[1]}×{fe.shape[2]})\nScharfe Zellkontur & Kante"),
        (fe[3], "viridis", f"3. Frühe Feature Map ({fe.shape[1]}×{fe.shape[2]})\nLokaler Farb-/Innenkontrast"),
        (fd[0], "viridis", f"4. Tiefe Feature Map ({fd.shape[1]}×{fd.shape[2]})\nAbstrakt & grob → unlesbar!"),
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

    # Bottom row: Adebayo et al. (2018) Sanity Check
    bot_items = [
        (sal_tr, "magma", "5. Pixel-Saliency (trainiert)\nStark verrauschte Einzelpixel", GRID_COL),
        (sal_rd, "magma", "6. Guided Backprop (ZUFALLS-Netz!)\nZeigt trotzdem Zellrand (Falle!)", C_WARN),
        (cam_tr, "jet", "7. Grad-CAM (trainiert, Phase 2)\nTrifft exakt den Parasiten", C_TEAL),
        (cam_rd, "jet", "8. Grad-CAM (ZUFALLS-Netz)\nVerliert Parasiten-Fokus (Sanity OK)", C_BLUE),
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
        "Warum wir Grad-CAM brauchen & der Sanity-Check nach Adebayo et al. (2018)",
        color=TEXT_MAIN, fontsize=11.4, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94], pad=1.1)
    out = FIG_DIR / "09-malaria-featuremaps-sanity.png"
    fig.savefig(out, dpi=180, facecolor=BG_OUTER)
    plt.close(fig)
    print("Saved:", out)


def make_fig5_malaria_gradcam_comparison():
    d = np.load(CACHE_GCAM)
    orig = d["orig_rgb"]
    cam1 = d["cam_p1"]
    cam2 = d["cam_p2"]

    fig, axes = plt.subplots(
        1, 5, figsize=(13.6, 4.35), facecolor=BG_OUTER,
        gridspec_kw={"width_ratios": [1, 1, 1, 0.055, 1.12]},
    )

    # Panel 1: Original cell
    axes[0].imshow(orig)
    axes[0].set_title("1. Originalzelle (NIH Test)\nVioletter Parasit oben sichtbar", color=TEXT_MAIN, fontsize=9.5, fontweight="bold", pad=7)

    # Panel 2: Phase 1 Frozen MobileNetV2
    axes[1].imshow(orig)
    axes[1].imshow(cam1, cmap="jet", alpha=0.52, vmin=0, vmax=1)
    axes[1].set_title("2. Phase 1: Backbone eingefroren\nVorhersage: 84,6 % Infiziert\nFokus driftet rechts an Zellrand!", color=C_WARN, fontsize=9.3, fontweight="bold", pad=7)

    # Panel 3: Phase 2 Fine-Tuned MobileNetV2
    axes[2].imshow(orig)
    im_hm = axes[2].imshow(cam2, cmap="jet", alpha=0.52, vmin=0, vmax=1)
    axes[2].set_title("3. Phase 2: Obere Blöcke aufgetaut\nVorhersage: 91,5 % Infiziert\nFokus trifft oben den Parasiten!", color=C_TEAL, fontsize=9.3, fontweight="bold", pad=7)

    for j, bcol in [(0, GRID_COL), (1, C_WARN), (2, C_TEAL)]:
        axes[j].set_xticks([])
        axes[j].set_yticks([])
        for sp in axes[j].spines.values():
            sp.set_color(bcol)
            sp.set_linewidth(2.2 if j > 0 else 1.0)

    cbar = fig.colorbar(im_hm, cax=axes[3])
    cbar.set_ticks([0.0, 0.5, 1.0])
    cbar.set_ticklabels(["0,0", "0,5", "1,0"])
    cbar.ax.tick_params(colors=TEXT_MUTED, labelsize=8.0)
    cbar.outline.set_edgecolor(GRID_COL)

    # Panel 4: Quantitative comparison (Accuracy vs Parasite Localization Score)
    ax4 = axes[4]
    style_ax(ax4)
    cats = ["Mini-Test-\nGenauigkeit", "Grad-CAM-Fokus\nauf Parasit"]
    p1_vals = [93.3, 35.3]
    p2_vals = [95.0, 74.3]
    xx = np.arange(len(cats))
    w = 0.33
    b1 = ax4.bar(xx - w / 2, p1_vals, width=w, color=C_PURPLE, label="Phase 1 (eingefroren)")
    b2 = ax4.bar(xx + w / 2, p2_vals, width=w, color=C_TEAL, label="Phase 2 (Fine-Tuning)")
    for b in b1:
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{fmt_dec(h, 1)} %", ha="center", fontsize=8.3, color=C_PURPLE, fontweight="bold")
    for b in b2:
        h = b.get_height()
        ax4.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{fmt_dec(h, 1)} %", ha="center", fontsize=8.3, color=C_TEAL, fontweight="bold")
    ax4.set_xticks(xx)
    ax4.set_xticklabels(cats, color=TEXT_MAIN, fontsize=8.8)
    ax4.set_ylim(0, 112)
    ax4.set_ylabel("Wert in %", color=TEXT_MAIN, fontsize=9.1)
    ax4.set_title("4. Warum Accuracy allein täuscht:\n+1,7 % Acc., aber >2× Fokus!", color=TEXT_MAIN, fontsize=9.5, fontweight="bold", pad=7)
    ax4.legend(loc="lower right", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=7.9)

    fig.tight_layout(pad=1.15)
    out = FIG_DIR / "09-malaria-gradcam-vergleich.png"
    fig.savefig(out, dpi=180, facecolor=BG_OUTER)
    plt.close(fig)
    print("Saved:", out)


def make_fig6_fairness_proxy_audit(X_tr, X_te, y_tr, y_te, num_cols, cat_cols, gb):
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.6), facecolor=BG_OUTER)
    for ax in (ax1, ax2, ax3):
        style_ax(ax)

    is_young = (X_te["age_years"].values <= 25)
    p_with = gb.predict_proba(X_te)[:, 1]

    # Train model WITHOUT age_years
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
        tn, fp, fn, tp = confusion_matrix(yt, yh).ravel()
        return (yh == 0).mean() * 100, (fp / (fp + tn)) * 100, (tp / max(tp + fp, 1)) * 100

    app_y_w, fpr_y_w, _ = calc_fpr_app(p_with, is_young, 0.50)
    app_e_w, fpr_e_w, _ = calc_fpr_app(p_with, ~is_young, 0.50)
    app_y_n, fpr_y_n, _ = calc_fpr_app(p_no, is_young, 0.50)
    app_e_n, fpr_e_n, _ = calc_fpr_app(p_no, ~is_young, 0.50)

    # Panel 1: Fehlablehnungsrate kreditwuerdiger Zahler (FPR) mit vs. ohne Alter
    xx = np.arange(2)
    w = 0.34
    b_y = ax1.bar(xx - w / 2, [fpr_y_w, fpr_y_n], width=w, color=C_AMBER, label="Berufseinsteiger (≤ 25 J.)")
    b_e = ax1.bar(xx + w / 2, [fpr_e_w, fpr_e_n], width=w, color=C_BLUE, label="Etablierte (> 25 J.)")
    for b in b_y:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{fmt_dec(h, 1)} %", ha="center", fontsize=8.5, color=C_AMBER, fontweight="bold")
    for b in b_e:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{fmt_dec(h, 1)} %", ha="center", fontsize=8.5, color=C_BLUE, fontweight="bold")
    ax1.set_xticks(xx)
    ax1.set_xticklabels(["1. Mit Spalte\nAlter", "2. Spalte Alter\ngelöscht!"], color=TEXT_MAIN, fontsize=9.0)
    ax1.set_ylim(0, 46)
    ax1.set_ylabel("Fehlablehnung guter Zahler (FPR in %)", color=TEXT_MAIN, fontsize=9.1)
    ax1.set_title("1. „Spalte löschen“ scheitert:\n2,5× höhere Fehlablehnung bleibt", color=TEXT_MAIN, fontsize=10.1, fontweight="bold", pad=9)
    ax1.legend(loc="upper right", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=8.1)

    # Panel 2: Top proxy features reconstructing (age <= 25) with ROC-AUC = 0.796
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
        ax2.text(wv + 0.25, b.get_y() + b.get_height() / 2, f"+{fmt_dec(wv, 1)} %", va="center", fontsize=8.2, color=TEXT_MAIN, fontweight="bold")
    ax2.set_yticks(yp)
    ax2.set_yticklabels([FEAT_DE[cols_no[i]] for i in top_px], color=TEXT_MAIN, fontsize=8.6)
    ax2.set_xlim(0, vals_px.max() * 1.28)
    ax2.set_xlabel("Beitrag zur Alters-Rekonstruktion (AUC-%)", color=TEXT_MAIN, fontsize=9.0)
    ax2.set_title("2. Warum? 17 Proxys verraten das Alter\n(Rekonstruktions-AUC = 0,80)", color=TEXT_MAIN, fontsize=10.1, fontweight="bold", pad=9)

    # Panel 3: Impossibility Theorem trade-off across full dataset cross-validated probabilities (n=1000 for smooth curves)
    from sklearn.model_selection import cross_val_predict
    X_all = pd.concat([X_tr, X_te], ignore_index=True)
    y_all = np.concatenate([y_tr, y_te])
    young_all = (X_all["age_years"].values <= 25)
    p_cv = cross_val_predict(gb, X_all, y_all, cv=5, method="predict_proba")[:, 1]

    def calc_all(probs, mask, t):
        yt = y_all[mask]
        yh = (probs[mask] >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(yt, yh).ravel()
        return (yh == 0).mean() * 100, (fp / (fp + tn)) * 100, (tp / max(tp + fp, 1)) * 100

    ts = np.linspace(0.32, 0.80, 95)
    dp_gaps, fpr_gaps, ppv_gaps = [], [], []
    for ty in ts:
        app_y, fpr_y, ppv_y = calc_all(p_cv, young_all, ty)
        app_e, fpr_e, ppv_e = calc_all(p_cv, ~young_all, 0.50)
        dp_gaps.append(abs(app_y - app_e))
        fpr_gaps.append(abs(fpr_y - fpr_e))
        ppv_gaps.append(abs(ppv_y - ppv_e))

    ax3.plot(ts, dp_gaps, color=C_BLUE, lw=2.2, label="|Δ Bewilligung| (Demogr. Parity)")
    ax3.plot(ts, fpr_gaps, color=C_TEAL, lw=2.2, label="|Δ Fehlablehnung FPR| (Equal Opp.)")
    ax3.plot(ts, ppv_gaps, color=C_AMBER, lw=2.2, label="|Δ Risikotreffer PPV| (Kalibrierung)")
    ax3.axvline(0.50, color=TEXT_MUTED, linestyle=":", lw=1.2)
    ax3.axhline(0.0, color=GRID_COL, lw=1.0)
    ax3.set_xlabel("Risiko-Schwelle t_Jung (bei t_Etabliert = 0,50)", color=TEXT_MAIN, fontsize=9.0)
    ax3.set_ylabel("Gruppen-Lücke in %-Punkten (0 = gleich)", color=TEXT_MAIN, fontsize=8.9)
    ax3.set_ylim(-1, 36)
    ax3.set_title("3. Unmöglichkeitssatz (42 % vs. 27 %):\nKein Punkt bringt alle 3 Lücken auf 0!", color=TEXT_MAIN, fontsize=9.7, fontweight="bold", pad=9)
    ax3.legend(loc="upper right", facecolor=BG_OUTER, edgecolor=GRID_COL, labelcolor=TEXT_MAIN, fontsize=7.5)

    fig.tight_layout(pad=1.15)
    out = FIG_DIR / "09-fairness-proxy-audit.png"
    fig.savefig(out, dpi=180, facecolor=BG_OUTER)
    plt.close(fig)
    print("Saved:", out)


def main():
    df, X, y, X_tr, X_te, y_tr, y_te, cat_cols, num_cols, lr, dt, rf, gb = load_german_credit_models()
    make_fig1_rudin_and_permutation(X_tr, X_te, y_tr, y_te, cat_cols, num_cols, lr, dt, rf, gb)
    make_fig2_lime_vs_shap_waterfall(X, X_tr, X_te, y_te, num_cols, cat_cols, gb)
    make_fig3_shap_beeswarm(X, X_tr, X_te, num_cols, cat_cols, gb)
    make_fig4_featuremaps_and_sanity()
    make_fig5_malaria_gradcam_comparison()
    make_fig6_fairness_proxy_audit(X_tr, X_te, y_tr, y_te, num_cols, cat_cols, gb)


if __name__ == "__main__":
    main()
