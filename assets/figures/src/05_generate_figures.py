#!/usr/bin/env python3
"""Reproduzierbares Grafik-Skript für Vorlesung 05 (Überwachtes Lernen II: Klassifikation).

Erzeugt alle Konzept- und Echtdaten-Grafiken für Kapitel 05 (--lang de|en|all):
1. 05-gerade-vs-sigmoid.png (Folie 10a: Warum eine Gerade bei 0/1-Klassen versagt & Sigmoid paßt)
2. 05-logloss-kurve.png (Folie 10b: Wie der Log-Loss falsche Wahrscheinlichkeiten bestraft)
3. 05-entscheidungsgrenzen-vergleich.png (6 Klassifikationsalgorithmen auf verrauschten Halbmonden)
4. 05-baum-gini-reinheit.png (Folie 18a: Gini-Unreinheit mit visuellen Punkte-Boxen bei 0 %, 50 %, 100 %)
5. 05-baum-tiefe-overfitting.png (Folie 18b: Overfitting eines einzelnen Entscheidungsbaums über max_depth)
6. 05-krankenhaus-case-study.png (Modell-Vergleich & Feature Importance auf 4.412 Patienten)
7. 05-thrombozyten-u-kurve.png (U-förmige stationäre Einweisungsquote nach Thrombozyten-Intervallen)

Aufruf: MPLCONFIGDIR=/tmp/mpl .venv/bin/python assets/figures/src/05_generate_figures.py --lang en
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR_DE = ROOT / "assets" / "figures"
FIG_DIR_EN = ROOT / "assets" / "figures" / "en"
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


def out_dir(lang: str) -> Path:
    d = FIG_DIR_EN if lang == "en" else FIG_DIR_DE
    d.mkdir(parents=True, exist_ok=True)
    return d


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    ax.grid(True, color=GRID_COL, linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.4)


def style_legend(ax: plt.Axes, loc: str = "best", fontsize: float = 8.6) -> None:
    leg = ax.legend(loc=loc, frameon=True, fontsize=fontsize)
    leg.get_frame().set_facecolor("#12161c")
    leg.get_frame().set_edgecolor("#334050")
    for t in leg.get_texts():
        t.set_color(TEXT_MAIN)


def fmt_pct(val: float, lang: str = "de") -> str:
    if lang == "en":
        return f"{val:.1f}%"
    return f"{val:.1f} %".replace(".", ",")


def build_line_vs_sigmoid(lang: str = "de") -> None:
    rng = np.random.default_rng(11)
    x0 = np.concatenate([rng.normal(-1.9, 0.72, 16), np.array([-4.4, -3.9])])
    x1 = np.concatenate([rng.normal(2.1, 0.72, 16), np.array([4.3, 5.1])])
    X_1d = np.concatenate([x0, x1]).reshape(-1, 1)
    y_1d = np.concatenate([np.zeros_like(x0), np.ones_like(x1)])

    ols = LinearRegression().fit(X_1d, y_1d)
    clf = LogisticRegression().fit(X_1d, y_1d)
    # Plot directly over z = w*x + b so that sigma(z) = 1 / (1 + exp(-z)) is exact everywhere
    z0 = clf.decision_function(x0.reshape(-1, 1))
    z1 = clf.decision_function(x1.reshape(-1, 1))
    z_all = np.concatenate([z0, z1]).reshape(-1, 1)
    ols_z = LinearRegression().fit(z_all, y_1d)
    zg = np.linspace(-5.6, 5.8, 320).reshape(-1, 1)
    sig_zg = 1.0 / (1.0 + np.exp(-zg.ravel()))
    # Keep scatter dots cleanly inside [-5.2, 5.4] by scaling raw x slightly before fit
    x0_s = x0 * 0.55
    x1_s = x1 * 0.55
    X_1d_s = np.concatenate([x0_s, x1_s]).reshape(-1, 1)
    clf_s = LogisticRegression(C=0.45).fit(X_1d_s, y_1d)
    z0 = clf_s.decision_function(x0_s.reshape(-1, 1))
    z1 = clf_s.decision_function(x1_s.reshape(-1, 1))
    z_all = np.concatenate([z0, z1]).reshape(-1, 1)
    ols_z = LinearRegression().fit(z_all, y_1d)

    en = lang == "en"
    fig, ax = plt.subplots(figsize=(7.6, 4.55), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)
    style_ax(ax)

    # Shaded invalid probability zones (< 0 and > 1)
    ax.axhspan(-0.34, 0.0, color=C_WARN, alpha=0.10)
    ax.axhspan(1.0, 1.38, color=C_WARN, alpha=0.10)
    ax.axhline(0.0, color="#495668", linewidth=1.3)
    ax.axhline(1.0, color="#495668", linewidth=1.3)
    ax.axhline(
        0.5,
        color=C_AMBER,
        linewidth=1.3,
        linestyle=":",
        label="Threshold p = 0.50 (Class 0 / Class 1 boundary)" if en else "Schwelle p = 0,50 (Grenze Klasse 0 / Klasse 1)",
    )
    ax.axvline(0.0, color=C_AMBER, linewidth=1.2, alpha=0.75)

    ax.plot(
        zg.ravel(),
        ols_z.predict(zg),
        color=C_WARN,
        linewidth=2.3,
        linestyle="--",
        label="Linear Regression (straight line)" if en else "Lineare Regression (Gerade)",
    )
    ax.plot(
        zg.ravel(),
        sig_zg,
        color=C_TEAL,
        linewidth=3.0,
        label="Sigmoid Curve σ(z) = 1 / (1 + e⁻ᶻ)" if en else "Sigmoid-Kurve σ(z) = 1 / (1 + e⁻ᶻ)",
    )
    ax.scatter(
        z0,
        np.zeros_like(z0),
        s=52,
        color=C_BLUE,
        edgecolors="#ffffff",
        linewidths=0.85,
        zorder=5,
        label="Class 0: outpatient (y = 0)" if en else "Klasse 0: ambulant (y = 0)",
    )
    ax.scatter(
        z1,
        np.ones_like(z1),
        s=52,
        color=C_AMBER,
        edgecolors="#ffffff",
        linewidths=0.85,
        zorder=5,
        label="Class 1: inpatient (y = 1)" if en else "Klasse 1: stationär (y = 1)",
    )

    # Direct problem annotations on the red line
    z_left_pt = -4.25
    y_left_bad = float(ols_z.predict(np.array([[z_left_pt]]))[0])
    ax.scatter([z_left_pt], [y_left_bad], s=65, color=C_WARN, edgecolors="#ffffff", zorder=6)
    ax.annotate(
        "Impossible: p < 0\n(below 0%!)" if en else "Unmöglich: p < 0\n(unter 0 %!)",
        xy=(z_left_pt, y_left_bad),
        xytext=(-2.55, -0.28),
        color=TEXT_MAIN,
        fontsize=8.7,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_WARN, lw=1.4),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#24181a", edgecolor=C_WARN, lw=1.1),
    )

    z_right_pt = 4.35
    y_right_bad = float(ols_z.predict(np.array([[z_right_pt]]))[0])
    ax.scatter([z_right_pt], [y_right_bad], s=65, color=C_WARN, edgecolors="#ffffff", zorder=6)
    ax.annotate(
        "Impossible: p > 1\n(above 100%!)" if en else "Unmöglich: p > 1\n(über 100 %!)",
        xy=(z_right_pt, y_right_bad),
        xytext=(1.20, 1.19),
        color=TEXT_MAIN,
        fontsize=8.7,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_WARN, lw=1.4),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#24181a", edgecolor=C_WARN, lw=1.1),
    )

    ax.text(
        -3.55,
        0.54,
        "← Prediction: Class 0" if en else "← Vorhersage: Klasse 0",
        color=C_BLUE,
        fontsize=9.0,
        fontweight="bold",
    )
    ax.text(
        0.45,
        0.41,
        "Prediction: Class 1 →" if en else "Vorhersage: Klasse 1 →",
        color=C_AMBER,
        fontsize=9.0,
        fontweight="bold",
    )

    ax.set_xlim(-5.6, 5.8)
    ax.set_ylim(-0.36, 1.42)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title(
        "Straight Line vs. Sigmoid Curve on 0/1 Classes" if en else "Gerade vs. Sigmoid-Kurve auf 0/1-Klassen",
        color=TEXT_MAIN,
        fontsize=11.4,
        fontweight="bold",
        pad=9,
    )
    ax.set_xlabel(
        "Linear score z = w·x + b (e.g., inflammation score)" if en else "Linearer Punktwert z = w·x + b (z. B. Entzündungs-Score)",
        color=TEXT_MUTED,
        fontsize=9.8,
    )
    ax.set_ylabel(
        "Estimated probability p" if en else "Geschätzte Wahrscheinlichkeit p",
        color=TEXT_MUTED,
        fontsize=9.8,
    )
    style_legend(ax, "upper left", fontsize=8.2)

    plt.tight_layout(pad=1.05)
    fig.savefig(out_dir(lang) / "05-gerade-vs-sigmoid.png", facecolor=BG_OUTER)
    plt.close(fig)


def build_logloss_curve(lang: str = "de") -> None:
    en = lang == "en"
    fig, ax = plt.subplots(figsize=(7.6, 4.55), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)
    style_ax(ax)

    p = np.linspace(0.015, 0.99, 320)
    loss_y1 = -np.log(p)
    loss_y0 = -np.log(1.0 - np.linspace(0.01, 0.985, 320))

    ax.plot(
        np.linspace(0.01, 0.985, 320),
        loss_y0,
        color="#5f748a",
        linewidth=1.6,
        linestyle="--",
        alpha=0.65,
        label="Opposite case y = 0:  Loss = −ln(1 − p)" if en else "Gegenfall y = 0:  Loss = −ln(1 − p)",
    )
    ax.plot(
        p,
        loss_y1,
        color=C_TEAL,
        linewidth=3.1,
        label="True class y = 1 (ill):  Loss = −ln(p)" if en else "Wahre Klasse y = 1 (krank):  Loss = −ln(p)",
    )

    # 3 concrete pedagogical example points along y = 1 curve
    # 1) Red: p = 0.08 -> Loss 2.53
    ax.scatter([0.08], [-np.log(0.08)], s=82, color=C_WARN, edgecolors="#ffffff", linewidths=1.2, zorder=6)
    ax.annotate(
        "1. Far off (p = 0.08)\n→ very high loss: 2.53" if en else "1. Weit daneben (p = 0,08)\n→ sehr hoher Fehler: 2,53",
        xy=(0.08, -np.log(0.08)),
        xytext=(0.20, 2.95),
        color=TEXT_MAIN,
        fontsize=8.9,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_WARN, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#24181a", edgecolor=C_WARN, lw=1.2),
    )

    # 2) Amber: p = 0.50 -> Loss 0.69
    ax.scatter([0.50], [-np.log(0.50)], s=82, color=C_AMBER, edgecolors="#ffffff", linewidths=1.2, zorder=6)
    ax.annotate(
        "2. Uncertain 50:50 (p = 0.50)\n→ moderate loss: 0.69" if en else "2. Unsicher 50:50 (p = 0,50)\n→ mittlerer Fehler: 0,69",
        xy=(0.50, -np.log(0.50)),
        xytext=(0.36, 1.62),
        color=TEXT_MAIN,
        fontsize=8.8,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#221e17", edgecolor=C_AMBER, lw=1.2),
    )

    # 3) Green: p = 0.95 -> Loss 0.05
    ax.scatter([0.95], [-np.log(0.95)], s=82, color=C_TEAL, edgecolors="#ffffff", linewidths=1.2, zorder=6)
    ax.annotate(
        "3. Nearly right (p = 0.95)\n→ loss near zero: 0.05" if en else "3. Fast richtig (p = 0,95)\n→ Fehler fast null: 0,05",
        xy=(0.95, -np.log(0.95)),
        xytext=(0.57, 0.72),
        color=TEXT_MAIN,
        fontsize=8.8,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#14221f", edgecolor=C_TEAL, lw=1.2),
    )

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 3.95)
    ax.set_title(
        "Binary Cross-Entropy (Log Loss) for a True Class 1 Case" if en else "Kreuzentropie (Log-Loss) für einen echten Fall der Klasse 1",
        color=TEXT_MAIN,
        fontsize=11.3,
        fontweight="bold",
        pad=9,
    )
    ax.set_xlabel(
        "Model's predicted probability p for class 1" if en else "Vom Modell geschätzte Wahrscheinlichkeit p für Klasse 1",
        color=TEXT_MUTED,
        fontsize=9.8,
    )
    ax.set_ylabel("Loss value (Log Loss)" if en else "Fehlerwert (Log-Loss)", color=TEXT_MUTED, fontsize=9.8)
    style_legend(ax, "upper right", fontsize=8.3)

    plt.tight_layout(pad=1.05)
    fig.savefig(out_dir(lang) / "05-logloss-kurve.png", facecolor=BG_OUTER)
    plt.close(fig)


def build_decision_boundaries_grid(lang: str = "de") -> None:
    en = lang == "en"
    X, y = make_moons(n_samples=320, noise=0.27, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.35, random_state=42, stratify=y)

    models = [
        (
            "1. Logistic Regression (Line)" if en else "1. Logistische Regression (Gerade)",
            make_pipeline(StandardScaler(), LogisticRegression()),
        ),
        ("2. Gaussian Naive Bayes", GaussianNB()),
        (
            "3. k-NN Classifier (k = 7)" if en else "3. k-NN Klassifikator (k = 7)",
            make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
        ),
        (
            "4. SVM with RBF Kernel" if en else "4. SVM mit RBF-Kernel",
            make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, gamma=1.0)),
        ),
        (
            "5. Single Tree (unconstrained: Overfit!)" if en else "5. Einzelbaum (unbegrenzt: Overfit!)",
            DecisionTreeClassifier(random_state=42),
        ),
        (
            "6. Random Forest (100 Trees)" if en else "6. Random Forest (100 Bäume)",
            RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
        ),
    ]

    cmap_bg = LinearSegmentedColormap.from_list("ml_bg", ["#1d3545", "#1f252e", "#463521"])
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - 0.45, X[:, 0].max() + 0.45, 220),
        np.linspace(X[:, 1].min() - 0.45, X[:, 1].max() + 0.45, 220),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]

    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.7), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    for ax, (title, mdl) in zip(axes.ravel(), models):
        style_ax(ax)
        mdl.fit(X_tr, y_tr)
        tr_acc = accuracy_score(y_tr, mdl.predict(X_tr)) * 100
        te_acc = accuracy_score(y_te, mdl.predict(X_te)) * 100

        if hasattr(mdl, "predict_proba"):
            zz = mdl.predict_proba(grid)[:, 1].reshape(xx.shape)
        else:
            df_val = mdl.decision_function(grid)
            zz = (1 / (1 + np.exp(-df_val))).reshape(xx.shape)

        ax.contourf(xx, yy, zz, levels=np.linspace(0, 1, 25), cmap=cmap_bg, alpha=0.88)
        line_col = C_WARN if "Overfit" in title else "#f0f3f6"
        ax.contour(xx, yy, zz, levels=[0.5], colors=[line_col], linewidths=2.0)

        ax.scatter(
            X_tr[y_tr == 0, 0],
            X_tr[y_tr == 0, 1],
            s=22,
            color=C_BLUE,
            edgecolors="#0f1318",
            linewidths=0.5,
            alpha=0.9,
            label="Class 0 (Train)" if en else "Klasse 0 (Train)",
        )
        ax.scatter(
            X_tr[y_tr == 1, 0],
            X_tr[y_tr == 1, 1],
            s=22,
            color=C_AMBER,
            edgecolors="#0f1318",
            linewidths=0.5,
            alpha=0.9,
            label="Class 1 (Train)" if en else "Klasse 1 (Train)",
        )

        badge_edge = C_WARN if "Overfit" in title else (C_TEAL if te_acc >= 88.0 else "#3c4a5c")
        ax.text(
            0.03,
            0.05,
            f"Train: {fmt_pct(tr_acc, lang)}  |  Test: {fmt_pct(te_acc, lang)}",
            transform=ax.transAxes,
            fontsize=8.8,
            fontweight="bold",
            color=TEXT_MAIN,
            bbox=dict(boxstyle="round,pad=0.28", facecolor="#12161ce8", edgecolor=badge_edge, lw=1.2),
        )
        ax.set_title(title, color=TEXT_MAIN, fontsize=10.3, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])

    axes[0, 0].legend(
        loc="upper right",
        frameon=True,
        fontsize=7.8,
        facecolor="#12161c",
        edgecolor="#334050",
        labelcolor=TEXT_MAIN,
    )
    plt.tight_layout(pad=1.05)
    fig.savefig(out_dir(lang) / "05-entscheidungsgrenzen-vergleich.png", facecolor=BG_OUTER)
    plt.close(fig)


def _draw_dot_urn(ax: plt.Axes, cx: float, cy: float, dot_colors: list[str], border_col: str) -> None:
    w, h = 0.145, 0.088
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor="#12161c",
        edgecolor=border_col,
        linewidth=1.3,
        zorder=6,
    )
    ax.add_patch(box)
    xs = [cx - 0.044, cx, cx + 0.044, cx - 0.044, cx, cx + 0.044]
    ys = [cy + 0.018, cy + 0.018, cy + 0.018, cy - 0.018, cy - 0.018, cy - 0.018]
    for x_d, y_d, col in zip(xs, ys, dot_colors):
        ax.scatter([x_d], [y_d], s=42, color=col, edgecolors="#ffffff", linewidths=0.6, zorder=7)


def build_tree_gini_purity(lang: str = "de") -> None:
    en = lang == "en"
    fig, ax = plt.subplots(figsize=(7.6, 4.55), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)
    style_ax(ax)

    p = np.linspace(1e-4, 1 - 1e-4, 400)
    gini = 2 * p * (1 - p)
    entropy_half = -0.5 * (p * np.log2(p) + (1 - p) * np.log2(1 - p))

    ax.plot(
        p,
        gini,
        color=C_TEAL,
        linewidth=3.1,
        label="Gini Impurity  G(p) = 2·p·(1 − p)" if en else "Gini-Unreinheit  G(p) = 2·p·(1 − p)",
    )
    ax.plot(
        p,
        entropy_half,
        color=C_BLUE,
        linewidth=2.0,
        linestyle="--",
        alpha=0.82,
        label="For comparison: Entropy H(p) / 2 (same shape)" if en else "Zum Vergleich: Entropie H(p) / 2 (gleiche Grundform)",
    )
    ax.axvline(0.5, color=GRID_COL, linewidth=1.2, linestyle="--")

    # Key points on Gini curve: p = 0, p = 0.5, p = 1
    ax.scatter([0.0, 1.0], [0.0, 0.0], s=78, color=C_TEAL, edgecolors="#ffffff", linewidths=1.2, zorder=6)
    ax.scatter([0.5], [0.5], s=86, color=C_AMBER, edgecolors="#ffffff", linewidths=1.2, zorder=6)

    # 3 visual dot-urn boxes positioned cleanly inside the arch with zero curve crossing
    _draw_dot_urn(ax, 0.22, 0.145, [C_BLUE] * 6, C_TEAL)
    ax.annotate("", xy=(0.012, 0.008), xytext=(0.145, 0.105), arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.6))
    ax.text(
        0.295,
        0.242,
        "Class 0 only (0%)\npure: Gini = 0.00" if en else "Nur Klasse 0 (0 %)\nrein: Gini = 0,00",
        ha="center",
        va="center",
        color=TEXT_MAIN,
        fontsize=8.4,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#14221f", edgecolor=C_TEAL, lw=1.1),
        zorder=8,
    )

    _draw_dot_urn(ax, 0.50, 0.385, [C_BLUE, C_AMBER, C_BLUE, C_AMBER, C_BLUE, C_AMBER], C_AMBER)
    ax.text(
        0.50,
        0.56,
        "50:50 mixed → maximum disorder (Gini = 0.50)" if en else "50 : 50 bunt gemischt → größte Unordnung (Gini = 0,50)",
        ha="center",
        va="center",
        color=TEXT_MAIN,
        fontsize=8.9,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#221e17", edgecolor=C_AMBER, lw=1.2),
        zorder=8,
    )

    _draw_dot_urn(ax, 0.78, 0.145, [C_AMBER] * 6, C_TEAL)
    ax.annotate("", xy=(0.988, 0.008), xytext=(0.855, 0.105), arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.6))
    ax.text(
        0.705,
        0.242,
        "Class 1 only (100%)\npure: Gini = 0.00" if en else "Nur Klasse 1 (100 %)\nrein: Gini = 0,00",
        ha="center",
        va="center",
        color=TEXT_MAIN,
        fontsize=8.4,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#14221f", edgecolor=C_TEAL, lw=1.1),
        zorder=8,
    )

    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.03, 0.63)
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(
        ["0% (Cl. 0 only)", "25%", "50% (50:50)", "75%", "100% (Cl. 1 only)"]
        if en
        else ["0 % (nur Kl. 0)", "25 %", "50 % (50:50)", "75 %", "100 % (nur Kl. 1)"]
    )
    ax.set_title(
        'Impurity of a Tree Node: 0 = Uniform ("Pure"), 0.50 = Mixed'
        if en
        else "Unreinheit eines Baumknotens: 0 = einheitlich („rein“), 0,50 = gemischt",
        color=TEXT_MAIN,
        fontsize=11.0,
        fontweight="bold",
        pad=9,
    )
    ax.set_xlabel(
        "Share p of class 1 in the group" if en else "Anteil p von Klasse 1 in der Gruppe",
        color=TEXT_MUTED,
        fontsize=9.8,
    )
    ax.set_ylabel("Gini Impurity G(p)" if en else "Gini-Unreinheit G(p)", color=TEXT_MUTED, fontsize=9.8)
    style_legend(ax, "lower center", fontsize=8.1)

    plt.tight_layout(pad=1.05)
    fig.savefig(out_dir(lang) / "05-baum-gini-reinheit.png", facecolor=BG_OUTER)
    plt.close(fig)


def build_tree_depth_overfitting(lang: str = "de") -> None:
    en = lang == "en"
    df = pd.read_csv(DATA_DIR / "krankenhaus.csv")
    df["SEX"] = df["SEX"].map({"F": 1, "M": 0})
    y = df["SOURCE"].map({"in": 1, "out": 0})
    X = df.drop(columns=["SOURCE"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

    depths = list(range(1, 21))
    tr_scores, te_scores = [], []
    for d in depths:
        dt = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_tr, y_tr)
        tr_scores.append(accuracy_score(y_tr, dt.predict(X_tr)) * 100)
        te_scores.append(accuracy_score(y_te, dt.predict(X_te)) * 100)

    fig, ax = plt.subplots(figsize=(7.6, 4.55), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)
    style_ax(ax)

    # 3 pedagogical zones
    ax.axvspan(0.6, 2.5, color="#64748b", alpha=0.10)
    ax.axvspan(2.5, 6.5, color=C_TEAL, alpha=0.09)
    ax.axvspan(6.5, 20.5, color=C_WARN, alpha=0.09)

    ax.text(1.55, 101.2, "Too shallow" if en else "Zu flach", ha="center", color=TEXT_MUTED, fontsize=8.2, fontweight="bold")
    ax.text(4.5, 101.2, "Good balance" if en else "Gute Balance", ha="center", color=C_TEAL, fontsize=8.8, fontweight="bold")
    ax.text(
        13.5,
        101.2,
        "Too deep: Memorization (Overfitting)" if en else "Zu tief: Auswendiglernen (Overfitting)",
        ha="center",
        color=C_WARN,
        fontsize=8.9,
        fontweight="bold",
    )

    ax.plot(
        depths,
        tr_scores,
        color=C_WARN,
        linewidth=2.6,
        marker="o",
        markersize=4.4,
        label="Training data (climbs to 100.0%)" if en else "Trainingsdaten (steigt bis auf 100,0 %)",
    )
    ax.plot(
        depths,
        te_scores,
        color=C_BLUE,
        linewidth=2.8,
        marker="s",
        markersize=4.6,
        label="Unseen test data (drops from depth 6 onward!)" if en else "Ungesehene Testdaten (sinkt ab Tiefe 6 wieder!)",
    )

    best_idx = int(np.argmax(te_scores))
    best_d = depths[best_idx]
    ax.scatter([best_d], [te_scores[best_idx]], s=92, color=C_TEAL, edgecolors="#ffffff", linewidths=1.3, zorder=6)
    ax.annotate(
        f"Best test result:\n5 sequential questions ({fmt_pct(te_scores[best_idx], lang)})"
        if en
        else f"Bestes Testergebnis:\n5 Fragen hintereinander ({fmt_pct(te_scores[best_idx], lang)})",
        xy=(best_d, te_scores[best_idx]),
        xytext=(2.4, 61.2),
        color=TEXT_MAIN,
        fontsize=8.8,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.32", facecolor="#14221f", edgecolor=C_TEAL, lw=1.2),
    )

    # Overfitting gap arrow at depth 20 (tr = 100.0 %, te = 66.1 %)
    ax.annotate("", xy=(20, te_scores[19] + 0.8), xytext=(20, tr_scores[19] - 0.8), arrowprops=dict(arrowstyle="<->", color=C_WARN, lw=1.6))
    ax.text(
        19.4,
        83.0,
        "Large gap:\n100.0% Train vs.\n66.1% Test!" if en else "Große Lücke:\n100,0 % Train vs.\n66,1 % Test!",
        ha="right",
        va="center",
        color=TEXT_MAIN,
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#24181a", edgecolor=C_WARN, lw=1.1),
    )

    ax.set_xlim(0.6, 20.5)
    ax.set_ylim(58, 104)
    ax.set_xticks([1, 3, 5, 8, 11, 14, 17, 20])
    ax.set_title(
        "Single Decision Tree: More Questions ≠ Better Model"
        if en
        else "Einzelner Entscheidungsbaum: Mehr Fragen ≠ besseres Modell",
        color=TEXT_MAIN,
        fontsize=11.1,
        fontweight="bold",
        pad=9,
    )
    ax.set_xlabel(
        "Number of question layers in tree (max_depth)" if en else "Anzahl Frageschichten im Baum (max_depth)",
        color=TEXT_MUTED,
        fontsize=9.8,
    )
    ax.set_ylabel("Accuracy (%)" if en else "Trefferquote / Accuracy (%)", color=TEXT_MUTED, fontsize=9.8)
    style_legend(ax, "lower right", fontsize=8.2)

    plt.tight_layout(pad=1.05)
    fig.savefig(out_dir(lang) / "05-baum-tiefe-overfitting.png", facecolor=BG_OUTER)
    plt.close(fig)


def build_krankenhaus_case_study(lang: str = "de") -> None:
    en = lang == "en"
    df = pd.read_csv(DATA_DIR / "krankenhaus.csv")
    df["SEX"] = df["SEX"].map({"F": 1, "M": 0})
    y = df["SOURCE"].map({"in": 1, "out": 0})
    X = df.drop(columns=["SOURCE"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

    specs = [
        ("Majority Baseline" if en else "Mehrheits-Baseline", DummyClassifier(strategy="most_frequent"), "#6b7785"),
        ("Single Tree (unconstrained)" if en else "Einzelbaum (unbegrenzt)", DecisionTreeClassifier(random_state=42), C_WARN),
        ("Gaussian Naive Bayes", GaussianNB(), "#7c99b4"),
        (
            "Logistic Regression" if en else "Logistische Regression",
            make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            C_BLUE,
        ),
        (
            "k-NN (k = 11, scaled)" if en else "k-NN (k = 11, skaliert)",
            make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=11)),
            "#6ba6c4",
        ),
        (
            "Single Tree (max_depth=5)" if en else "Einzelbaum (max_depth=5)",
            DecisionTreeClassifier(max_depth=5, random_state=42),
            C_AMBER,
        ),
        ("SVM (RBF Kernel)" if en else "SVM (RBF-Kernel)", make_pipeline(StandardScaler(), SVC()), "#5c9ead"),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05, random_state=42),
            C_TEAL,
        ),
        (
            "Gradient Boosting",
            GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42),
            C_TEAL,
        ),
        (
            "Random Forest (200 Trees)" if en else "Random Forest (200 Bäume)",
            RandomForestClassifier(n_estimators=200, random_state=42),
            "#4ac29a",
        ),
    ]

    names, accs, cols = [], [], []
    rf_fitted = None
    for label, mdl, col in specs:
        mdl.fit(X_tr, y_tr)
        if "Random Forest" in label:
            rf_fitted = mdl
        names.append(label)
        accs.append(accuracy_score(y_te, mdl.predict(X_te)) * 100)
        cols.append(col)

    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    ax = axes[0]
    style_ax(ax)
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, accs, color=cols, edgecolor="#101419", height=0.66)
    ax.axvline(accs[0], color="#8a94a0", linestyle="--", linewidth=1.2)
    for bar, val in zip(bars, accs):
        ax.text(
            val + 0.45,
            bar.get_y() + bar.get_height() / 2,
            fmt_pct(val, lang),
            va="center",
            ha="left",
            color=TEXT_MAIN,
            fontsize=8.8,
            fontweight="bold",
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, color=TEXT_MAIN, fontsize=8.9)
    ax.set_xlim(50, 81.8)
    ax.set_title(
        "Test Accuracy on 1,324 Patients (Baseline: 59.6%)"
        if en
        else "Test-Genauigkeit auf 1.324 Patienten (Baseline: 59,6 %)",
        color=TEXT_MAIN,
        fontsize=10.5,
        fontweight="bold",
        pad=9,
    )
    ax.set_xlabel(
        "Test Accuracy on unseen patient records (%)" if en else "Test-Accuracy auf ungesehenen Patientendaten (%)",
        color=TEXT_MUTED,
        fontsize=9.6,
    )

    ax = axes[1]
    style_ax(ax)
    feat_labels = (
        {
            "THROMBOCYTE": "Platelets (THROMBOCYTE)",
            "HAEMATOCRIT": "Hematocrit (cell share %)",
            "LEUCOCYTE": "Leukocytes (white blood cells)",
            "AGE": "Age (years)",
            "MCV": "MCV (cell volume)",
            "ERYTHROCYTE": "Erythrocytes (red blood cells)",
            "HAEMOGLOBINS": "Hemoglobin (blood pigment)",
            "MCH": "MCH (hemoglobin/cell)",
            "MCHC": "MCHC (concentration)",
            "SEX": "Sex (F / M)",
        }
        if en
        else {
            "THROMBOCYTE": "Thrombozyten (Blutplättchen)",
            "HAEMATOCRIT": "Hämatokrit (Zellanteil %)",
            "LEUCOCYTE": "Leukozyten (weiße Blutk.)",
            "AGE": "Alter (Jahre)",
            "MCV": "MCV (Zellvolumen)",
            "ERYTHROCYTE": "Erythrozyten (rote Blutk.)",
            "HAEMOGLOBINS": "Hämoglobin (Blutfarbstoff)",
            "MCH": "MCH (Hämoglobin/Zelle)",
            "MCHC": "MCHC (Konzentration)",
            "SEX": "Geschlecht (F / M)",
        }
    )
    imp = rf_fitted.feature_importances_ * 100
    order = np.argsort(imp)
    sorted_labels = [feat_labels[X.columns[i]] for i in order]
    sorted_imp = imp[order]
    f_cols = [C_TEAL if v >= 12.0 else C_BLUE for v in sorted_imp]

    bars2 = ax.barh(np.arange(len(order)), sorted_imp, color=f_cols, edgecolor="#101419", height=0.66)
    for bar, val in zip(bars2, sorted_imp):
        ax.text(
            val + 0.35,
            bar.get_y() + bar.get_height() / 2,
            fmt_pct(val, lang),
            va="center",
            ha="left",
            color=TEXT_MAIN,
            fontsize=8.8,
            fontweight="bold",
        )
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(sorted_labels, color=TEXT_MAIN, fontsize=8.9)
    ax.set_xlim(0, 26.5)
    ax.set_title("Feature Importance (Random Forest)", color=TEXT_MAIN, fontsize=10.5, fontweight="bold", pad=9)
    ax.set_xlabel(
        "Relative decision contribution (%)" if en else "Relativer Entscheidungsbeitrag (%)",
        color=TEXT_MUTED,
        fontsize=9.6,
    )

    plt.tight_layout(pad=1.25)
    fig.savefig(out_dir(lang) / "05-krankenhaus-case-study.png", facecolor=BG_OUTER)
    plt.close(fig)


def build_thrombozyten_u_kurve(lang: str = "de") -> None:
    en = lang == "en"
    df = pd.read_csv(DATA_DIR / "krankenhaus.csv")
    y = (df["SOURCE"] == "in").astype(int)
    overall_pct = float(y.mean()) * 100.0

    bins = [-np.inf, 100, 150, 200, 350, 450, 600, np.inf]
    labels = ["<100", "100–149", "150–199", "200–349", "350–449", "450–599", "≥600"]
    df_plot = pd.DataFrame({"throm": df["THROMBOCYTE"], "y": y})
    df_plot["bin"] = pd.cut(df_plot["throm"], bins=bins, labels=labels, right=False)
    stats = df_plot.groupby("bin", observed=False)["y"].agg(["count", "mean"])
    counts = stats["count"].to_numpy()
    rates = stats["mean"].to_numpy() * 100.0

    # 1D-Logistische Regression auf Thrombozyten zur schematischen Gegenüberstellung
    clf_1d = LogisticRegression().fit(df[["THROMBOCYTE"]], y)
    bin_centers = pd.DataFrame({"THROMBOCYTE": [70.0, 125.0, 175.0, 275.0, 400.0, 525.0, 660.0]})
    lr_probs = clf_1d.predict_proba(bin_centers)[:, 1] * 100.0

    fig, ax = plt.subplots(figsize=(8.0, 4.7), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)
    style_ax(ax)

    x_pos = np.arange(len(labels))
    # Farben: Normalbereich in Petrol/Teal, erhöhte Rand-Risiken in Amber (Rot nur für Fehler/Versagen)
    bar_cols = [C_AMBER, C_AMBER, C_BLUE, C_TEAL, C_TEAL, C_BLUE, C_AMBER]
    bars = ax.bar(x_pos, rates, width=0.58, color=bar_cols, edgecolor="#101419", linewidth=0.9, zorder=3)

    # Waagerechte Gesamtquote
    ax.axhline(
        overall_pct,
        color=TEXT_MUTED,
        linestyle="--",
        linewidth=1.3,
        zorder=2,
        label=(
            f"Overall dataset rate ({fmt_pct(overall_pct, lang)}, n = 4,412)"
            if en
            else f"Gesamtquote im Datensatz ({fmt_pct(overall_pct, lang)}, n = 4.412)"
        ),
    )

    # U-Verbindungslinie über Balkenspitzen
    ax.plot(
        x_pos,
        rates,
        color=TEXT_MAIN,
        marker="o",
        markersize=5.2,
        linewidth=2.1,
        zorder=5,
        label="Observed U-shape (both ends elevated)" if en else "Beobachtete U-Form (beide Ränder erhöht)",
    )

    # Gestrichelte schematische Gerade / monotone Tendenz der Logistischen Regression (Rot = verfehlt U-Form)
    ax.plot(
        x_pos,
        lr_probs,
        color=C_WARN,
        linestyle="--",
        linewidth=2.2,
        zorder=4,
        label="Logistic Regression (monotonically falling only)" if en else "Logistische Regression (nur monoton fallend)",
    )

    # Prozentwerte sauber platziert (ohne Linien-Überlappung)
    for i, (bar, r_val) in enumerate(zip(bars, rates)):
        bx = bar.get_x() + bar.get_width() / 2
        if i in (3, 4, 5):
            ax.text(
                bx,
                r_val - 4.2,
                fmt_pct(r_val, lang),
                ha="center",
                va="top",
                color="#0f1318",
                fontsize=8.6,
                fontweight="bold",
                zorder=6,
            )
        elif i == 2:
            ax.text(
                bx,
                r_val + 6.4,
                fmt_pct(r_val, lang),
                ha="center",
                va="bottom",
                color=TEXT_MAIN,
                fontsize=8.6,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.16", facecolor=BG_PANEL, edgecolor="none", alpha=0.86),
                zorder=6,
            )
        else:
            ax.text(
                bx,
                r_val + 3.0,
                fmt_pct(r_val, lang),
                ha="center",
                va="bottom",
                color=TEXT_MAIN,
                fontsize=8.6,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.16", facecolor=BG_PANEL, edgecolor="none", alpha=0.82),
                zorder=6,
            )

    ax.annotate(
        "Normal range:\nlowest risk" if en else "Normalbereich:\nniedrigstes Risiko",
        xy=(3, rates[3] + 1.5),
        xytext=(3.0, 62.5),
        ha="center",
        color=TEXT_MAIN,
        fontsize=8.3,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#14221f", edgecolor=C_TEAL, lw=1.1),
        zorder=7,
    )

    ax.annotate(
        "Misses right-hand\nrise (≥600)!" if en else "Verfehlt rechten\nAnstieg (≥600)!",
        xy=(6, lr_probs[6] + 1.0),
        xytext=(5.0, 70.5),
        ha="center",
        color=TEXT_MAIN,
        fontsize=8.1,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_WARN, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#24181a", edgecolor=C_WARN, lw=1.1),
        zorder=7,
    )

    if en:
        tick_labels = [f"{lbl}\n(n = {n_val:,})" for lbl, n_val in zip(labels, counts)]
    else:
        tick_labels = [f"{lbl}\n(n = {n_val:,})".replace(",", ".") for lbl, n_val in zip(labels, counts)]
    ax.set_xticks(x_pos)
    ax.set_xticklabels(tick_labels, color=TEXT_MAIN, fontsize=8.4)
    ax.set_ylim(0, 106)
    ax.set_title(
        "Inpatient Admission Rate by Platelet Interval (n = 4,412)"
        if en
        else "Stationäre Aufnahmequote nach Thrombozyten-Intervallen (n = 4.412)",
        color=TEXT_MAIN,
        fontsize=11.0,
        fontweight="bold",
        pad=9,
    )
    ax.set_xlabel(
        "Platelets / Thrombocytes (thousand/µl) with sample size n"
        if en
        else "Thrombozyten / Blutplättchen (Tsd./µl) mit Fallzahl n",
        color=TEXT_MUTED,
        fontsize=9.6,
    )
    ax.set_ylabel("Inpatient admission rate (%)" if en else "Stationäre Aufnahmequote (%)", color=TEXT_MUTED, fontsize=9.6)
    style_legend(ax, "upper right", fontsize=8.0)

    plt.tight_layout(pad=1.05)
    fig.savefig(out_dir(lang) / "05-thrombozyten-u-kurve.png", facecolor=BG_OUTER)
    plt.close(fig)


def generate_for_lang(lang: str) -> None:
    build_line_vs_sigmoid(lang)
    build_logloss_curve(lang)
    build_decision_boundaries_grid(lang)
    build_tree_gini_purity(lang)
    build_tree_depth_overfitting(lang)
    build_krankenhaus_case_study(lang)
    build_thrombozyten_u_kurve(lang)
    print(f"Generated all 7 figures for Lecture 05 ({lang}) into {out_dir(lang)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Lecture 05 figures in de, en, or all.")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="de")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]
    for lg in langs:
        generate_for_lang(lg)
