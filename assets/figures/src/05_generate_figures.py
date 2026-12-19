#!/usr/bin/env python3
"""Reproduzierbares Grafik-Skript für Vorlesung 05 (Überwachtes Lernen II: Klassifikation).

Erzeugt alle Konzept- und Echtdaten-Grafiken für Kapitel 05:
1. 05-sigmoid-und-logloss.png (Lineare Regression vs. Sigmoid auf 0/1-Klassen & Kreuzentropie / Log-Loss)
2. 05-entscheidungsgrenzen-vergleich.png (6 Klassifikationsfamilien auf verrauschten Halbmonden mit Train- vs. Test-Acc)
3. 05-baum-reinheit-und-tiefe.png (Gini-Unreinheit vs. Entropie & Baumtiefe-Overfitting auf Krankenhaus.csv)
4. 05-krankenhaus-case-study.png (Echter Modell-Benchmark & Feature Importance auf 4.412 Patienten)

Aufruf: MPLCONFIGDIR=/tmp/mpl .venv/bin/python assets/figures/src/05_generate_figures.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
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
from sklearn.metrics import accuracy_score, roc_auc_score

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


def style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID_COL)
    ax.grid(True, color=GRID_COL, linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.2)


def style_legend(ax: plt.Axes, loc: str = "best", fontsize: float = 8.6) -> None:
    leg = ax.legend(loc=loc, frameon=True, fontsize=fontsize)
    leg.get_frame().set_facecolor("#12161c")
    leg.get_frame().set_edgecolor("#334050")
    for t in leg.get_texts():
        t.set_color(TEXT_MAIN)


def fmt_pct(val: float) -> str:
    return f"{val:.1f} %".replace(".", ",")


def build_sigmoid_and_logloss() -> None:
    rng = np.random.default_rng(11)
    # 1D illustrative risk score (e.g. standardized inflammation / lab score)
    x0 = np.concatenate([rng.normal(-1.9, 0.72, 16), np.array([-4.4, -3.9])])
    x1 = np.concatenate([rng.normal(2.1, 0.72, 16), np.array([4.3, 5.1])])
    X_1d = np.concatenate([x0, x1]).reshape(-1, 1)
    y_1d = np.concatenate([np.zeros_like(x0), np.ones_like(x1)])

    ols = LinearRegression().fit(X_1d, y_1d)
    clf = LogisticRegression().fit(X_1d, y_1d)
    xg = np.linspace(-5.0, 5.6, 300).reshape(-1, 1)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    # Panel 1: Linear Regression fails on 0/1 classes vs. Sigmoid
    ax = axes[0]
    style_ax(ax)
    ax.axhline(0.0, color=GRID_COL, linewidth=1.1)
    ax.axhline(1.0, color=GRID_COL, linewidth=1.1)
    ax.axhline(0.5, color=C_AMBER, linewidth=1.2, linestyle=":", label="Entscheidungsschwelle p = 0,50")
    ax.plot(xg.ravel(), ols.predict(xg), color=C_WARN, linewidth=2.1, linestyle="--",
            label="Lineare Regression (schießt < 0 und > 1!)")
    ax.plot(xg.ravel(), clf.predict_proba(xg)[:, 1], color=C_TEAL, linewidth=2.8,
            label="Logistische Regression: σ(w·x + b) ∈ (0, 1)")
    ax.scatter(x0, np.zeros_like(x0), s=46, color=C_BLUE, edgecolors="#ffffff", linewidths=0.8,
               zorder=5, label="Klasse 0: ambulant (y = 0)")
    ax.scatter(x1, np.ones_like(x1), s=46, color=C_AMBER, edgecolors="#ffffff", linewidths=0.8,
               zorder=5, label="Klasse 1: stationär (y = 1)")
    x_bound = -clf.intercept_[0] / clf.coef_[0, 0]
    ax.axvline(x_bound, color=C_AMBER, linewidth=1.2, alpha=0.8)
    ax.set_xlim(-5.0, 5.6)
    ax.set_ylim(-0.26, 1.44)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_title("Warum eine Gerade bei 0/1-Klassen versagt & Sigmoid paßt", color=TEXT_MAIN,
                 fontsize=10.8, fontweight="bold", pad=9)
    ax.set_xlabel("Standardisierter Risiko-Score z (z. B. Entzündungswert)", color=TEXT_MUTED, fontsize=9.8)
    ax.set_ylabel("Geschätzte Wahrscheinlichkeit p", color=TEXT_MUTED, fontsize=9.8)
    style_legend(ax, "upper left", fontsize=8.0)

    # Panel 2: Binary Cross-Entropy (Log-Loss)
    ax = axes[1]
    style_ax(ax)
    p = np.linspace(0.015, 0.985, 300)
    loss_y1 = -np.log(p)
    loss_y0 = -np.log(1.0 - p)
    ax.plot(p, loss_y1, color=C_TEAL, linewidth=2.6, label="Wahre Klasse y = 1:  Loss = −ln(p)")
    ax.plot(p, loss_y0, color=C_BLUE, linewidth=2.6, linestyle="-.", label="Wahre Klasse y = 0:  Loss = −ln(1 − p)")
    ax.scatter([0.08], [-np.log(0.08)], s=70, color=C_WARN, edgecolors="#ffffff", linewidths=1.1, zorder=6)
    ax.annotate("Falsch trotz hoher Sicherheit!\n(y=1, aber p=0,08 → hoher Strafwert 2,53)",
                xy=(0.08, -np.log(0.08)), xytext=(0.23, 2.82),
                color=TEXT_MAIN, fontsize=8.7, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_WARN, lw=1.4),
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#24181a", edgecolor=C_WARN, lw=1.1))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 4.2)
    ax.set_title("Kreuzentropie (Log-Loss): Hohe Strafe bei sicherer Fehlvorhersage", color=TEXT_MAIN,
                 fontsize=10.5, fontweight="bold", pad=9)
    ax.set_xlabel("Vom Modell geschätzte Wahrscheinlichkeit p für Klasse 1", color=TEXT_MUTED, fontsize=9.8)
    ax.set_ylabel("Verlustwert L(y, p)", color=TEXT_MUTED, fontsize=9.8)
    style_legend(ax, "upper center", fontsize=8.4)

    plt.tight_layout(pad=1.25)
    fig.savefig(FIG_DIR / "05-sigmoid-und-logloss.png", facecolor=BG_OUTER)
    plt.close(fig)


def build_decision_boundaries_grid() -> None:
    X, y = make_moons(n_samples=320, noise=0.27, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.35, random_state=42, stratify=y)

    models = [
        ("1. Logistische Regression (Gerade)", make_pipeline(StandardScaler(), LogisticRegression())),
        ("2. Gaussian Naive Bayes", GaussianNB()),
        ("3. k-NN Klassifikator (k = 7)", make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7))),
        ("4. SVM mit RBF-Kernel", make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, gamma=1.0))),
        ("5. Einzelbaum (unbegrenzt: Overfit!)", DecisionTreeClassifier(random_state=42)),
        ("6. Random Forest (100 Bäume)", RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)),
    ]

    cmap_bg = LinearSegmentedColormap.from_list("ml_bg", ["#1d3545", "#1f252e", "#463521"])
    xx, yy = np.meshgrid(np.linspace(X[:, 0].min() - 0.45, X[:, 0].max() + 0.45, 220),
                         np.linspace(X[:, 1].min() - 0.45, X[:, 1].max() + 0.45, 220))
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

        ax.scatter(X_tr[y_tr == 0, 0], X_tr[y_tr == 0, 1], s=22, color=C_BLUE, edgecolors="#0f1318",
                   linewidths=0.5, alpha=0.9, label="Klasse 0 (Train)")
        ax.scatter(X_tr[y_tr == 1, 0], X_tr[y_tr == 1, 1], s=22, color=C_AMBER, edgecolors="#0f1318",
                   linewidths=0.5, alpha=0.9, label="Klasse 1 (Train)")

        badge_edge = C_WARN if "Overfit" in title else (C_TEAL if te_acc >= 88.0 else "#3c4a5c")
        ax.text(0.03, 0.05, f"Train: {fmt_pct(tr_acc)}  |  Test: {fmt_pct(te_acc)}",
                transform=ax.transAxes, fontsize=8.8, fontweight="bold", color=TEXT_MAIN,
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#12161ce8", edgecolor=badge_edge, lw=1.2))
        ax.set_title(title, color=TEXT_MAIN, fontsize=10.3, fontweight="bold", pad=6)
        ax.set_xticks([])
        ax.set_yticks([])

    axes[0, 0].legend(loc="upper right", frameon=True, fontsize=7.8,
                      facecolor="#12161c", edgecolor="#334050", labelcolor=TEXT_MAIN)
    plt.tight_layout(pad=1.05)
    fig.savefig(FIG_DIR / "05-entscheidungsgrenzen-vergleich.png", facecolor=BG_OUTER)
    plt.close(fig)


def build_tree_purity_and_depth() -> None:
    df = pd.read_csv(DATA_DIR / "krankenhaus.csv")
    df["SEX"] = df["SEX"].map({"F": 1, "M": 0})
    y = df["SOURCE"].map({"in": 1, "out": 0})
    X = df.drop(columns=["SOURCE"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    # Panel 1: Gini vs. Scaled Entropy
    ax = axes[0]
    style_ax(ax)
    p = np.linspace(1e-4, 1 - 1e-4, 400)
    gini = 2 * p * (1 - p)
    entropy_half = -0.5 * (p * np.log2(p) + (1 - p) * np.log2(1 - p))
    miscls = 1 - np.maximum(p, 1 - p)

    ax.plot(p, gini, color=C_TEAL, linewidth=2.7, label="Gini-Unreinheit  G(p) = 2p(1 − p)")
    ax.plot(p, entropy_half, color=C_BLUE, linewidth=2.4, linestyle="--",
            label="Skalierte Entropie  H(p) / 2")
    ax.plot(p, miscls, color=C_AMBER, linewidth=1.9, linestyle=":",
            label="Reiner Klassifikationsfehler  1 − max(p, 1 − p)")
    ax.axvline(0.5, color=GRID_COL, linewidth=1.1, linestyle="--")
    ax.scatter([0.5], [0.5], s=65, color=C_TEAL, edgecolors="#ffffff", linewidths=1.1, zorder=5)
    ax.annotate("Maximale Unordnung (50 : 50 → G = 0,50)", xy=(0.5, 0.5), xytext=(0.5, 0.565),
                ha="center", color=TEXT_MAIN, fontsize=8.8, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.3),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#12161c", edgecolor="#334050"))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 0.63)
    ax.set_title("Knoten-Reinheit: Gini & Entropie (0 = perfekt rein)", color=TEXT_MAIN,
                 fontsize=10.5, fontweight="bold", pad=9)
    ax.set_xlabel("Anteil p der Klasse 1 im Knoten", color=TEXT_MUTED, fontsize=9.8)
    ax.set_ylabel("Unreinheitsmaß", color=TEXT_MUTED, fontsize=9.8)
    style_legend(ax, "lower center", fontsize=8.0)

    # Panel 2: Depth curve on real Krankenhaus dataset
    ax = axes[1]
    style_ax(ax)
    depths = list(range(1, 21))
    tr_scores, te_scores = [], []
    for d in depths:
        dt = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_tr, y_tr)
        tr_scores.append(accuracy_score(y_tr, dt.predict(X_tr)) * 100)
        te_scores.append(accuracy_score(y_te, dt.predict(X_te)) * 100)

    rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr)
    rf_te = accuracy_score(y_te, rf.predict(X_te)) * 100

    ax.plot(depths, tr_scores, color=C_WARN, linewidth=2.4, marker="o", markersize=4.0,
            label="Einzelbaum: Training (klettert auf 100,0 %!)")
    ax.plot(depths, te_scores, color=C_BLUE, linewidth=2.6, marker="s", markersize=4.2,
            label="Einzelbaum: Test (kippt ab Tiefe 5 ab)")
    ax.axhline(rf_te, color=C_TEAL, linewidth=2.3, linestyle="--",
               label=f"Random Forest (200 Bäume): {fmt_pct(rf_te)} Test")
    best_idx = int(np.argmax(te_scores))
    best_d = depths[best_idx]
    ax.scatter([best_d], [te_scores[best_idx]], s=85, color=C_AMBER, edgecolors="#ffffff", linewidths=1.2, zorder=6)
    ax.annotate(f"Optimum Einzelbaum:\nmax_depth = {best_d} ({fmt_pct(te_scores[best_idx])})",
                xy=(best_d, te_scores[best_idx]), xytext=(3.0, 61.2),
                color=TEXT_MAIN, fontsize=8.8, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=C_AMBER, lw=1.4),
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#12161c", edgecolor=C_AMBER))
    ax.set_xlim(1, 20)
    ax.set_ylim(58, 102)
    ax.set_xticks([1, 3, 5, 8, 11, 14, 17, 20])
    ax.set_title("Krankenhaus-Daten: Einzelbaum überpaßt, Random Forest stabil",
                 color=TEXT_MAIN, fontsize=10.5, fontweight="bold", pad=9)
    ax.set_xlabel("Maximale Baumtiefe (max_depth)", color=TEXT_MUTED, fontsize=9.8)
    ax.set_ylabel("Genauigkeit / Accuracy (%)", color=TEXT_MUTED, fontsize=9.8)
    style_legend(ax, "center right", fontsize=8.0)

    plt.tight_layout(pad=1.25)
    fig.savefig(FIG_DIR / "05-baum-reinheit-und-tiefe.png", facecolor=BG_OUTER)
    plt.close(fig)


def build_krankenhaus_case_study() -> None:
    df = pd.read_csv(DATA_DIR / "krankenhaus.csv")
    df["SEX"] = df["SEX"].map({"F": 1, "M": 0})
    y = df["SOURCE"].map({"in": 1, "out": 0})
    X = df.drop(columns=["SOURCE"])
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

    specs = [
        ("Mehrheits-Baseline", DummyClassifier(strategy="most_frequent"), "#6b7785"),
        ("Einzelbaum (unbegrenzt)", DecisionTreeClassifier(random_state=42), C_WARN),
        ("Gaussian Naive Bayes", GaussianNB(), "#7c99b4"),
        ("Logistische Regression", make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), C_BLUE),
        ("Einzelbaum (max_depth=5)", DecisionTreeClassifier(max_depth=5, random_state=42), C_AMBER),
        ("SVM (RBF-Kernel)", make_pipeline(StandardScaler(), SVC()), "#5c9ead"),
        ("HistGradientBoosting", HistGradientBoostingClassifier(max_iter=200, max_depth=5, learning_rate=0.05, random_state=42), C_TEAL),
        ("Gradient Boosting", GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=42), C_TEAL),
        ("Random Forest (200 Bäume)", RandomForestClassifier(n_estimators=200, random_state=42), "#4ac29a"),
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

    # Panel 1: Model benchmark on 1,324 test patients
    ax = axes[0]
    style_ax(ax)
    y_pos = np.arange(len(names))
    bars = ax.barh(y_pos, accs, color=cols, edgecolor="#101419", height=0.66)
    ax.axvline(accs[0], color="#8a94a0", linestyle="--", linewidth=1.2)
    for bar, val in zip(bars, accs):
        ax.text(val + 0.45, bar.get_y() + bar.get_height() / 2, fmt_pct(val),
                va="center", ha="left", color=TEXT_MAIN, fontsize=8.8, fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, color=TEXT_MAIN, fontsize=8.9)
    ax.set_xlim(50, 81.8)
    ax.set_title("Test-Genauigkeit auf 1.324 Patienten (Baseline: 59,6 %)", color=TEXT_MAIN,
                 fontsize=10.5, fontweight="bold", pad=9)
    ax.set_xlabel("Test-Accuracy auf ungesehenen Patientendaten (%)", color=TEXT_MUTED, fontsize=9.6)

    # Panel 2: Feature Importance (Random Forest)
    ax = axes[1]
    style_ax(ax)
    ger_labels = {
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
    imp = rf_fitted.feature_importances_ * 100
    order = np.argsort(imp)
    sorted_labels = [ger_labels[X.columns[i]] for i in order]
    sorted_imp = imp[order]
    f_cols = [C_TEAL if v >= 12.0 else C_BLUE for v in sorted_imp]

    bars2 = ax.barh(np.arange(len(order)), sorted_imp, color=f_cols, edgecolor="#101419", height=0.66)
    for bar, val in zip(bars2, sorted_imp):
        ax.text(val + 0.35, bar.get_y() + bar.get_height() / 2, fmt_pct(val),
                va="center", ha="left", color=TEXT_MAIN, fontsize=8.8, fontweight="bold")
    ax.set_yticks(np.arange(len(order)))
    ax.set_yticklabels(sorted_labels, color=TEXT_MAIN, fontsize=8.9)
    ax.set_xlim(0, 26.5)
    ax.set_title("Feature Importance (Random Forest)", color=TEXT_MAIN,
                 fontsize=10.5, fontweight="bold", pad=9)
    ax.set_xlabel("Relativer Entscheidungsbeitrag (%)", color=TEXT_MUTED, fontsize=9.6)

    plt.tight_layout(pad=1.25)
    fig.savefig(FIG_DIR / "05-krankenhaus-case-study.png", facecolor=BG_OUTER)
    plt.close(fig)


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    build_sigmoid_and_logloss()
    build_decision_boundaries_grid()
    build_tree_purity_and_depth()
    build_krankenhaus_case_study()
    print("Generated all 4 figures for Vorlesung 05 successfully.")
