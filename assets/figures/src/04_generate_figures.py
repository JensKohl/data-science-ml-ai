#!/usr/bin/env python3
"""Reproduzierbares Grafik-Skript für Vorlesung 04 (Überwachtes Lernen I: Regression).

Erzeugt alle Konzept- und Echtdaten-Grafiken für Kapitel 04:
1. 04-mse-vs-mae-ausreisser.png (Residuen-Quadrate & Robustheit von MAE vs. MSE)
2. 04-sinus-modellvergleich.png (Verrauschte Sinuskurve aus V06 mit Train- vs. Test-R²)
3. 04-ridge-vs-lasso.png (Polynom-Overfitting & Ridge L2 vs. Lasso L1 Gewichte)
4. 04-california-housing-case.png (California Housing Test-Vorhersagen & Koeffizienten)

Aufruf: MPLCONFIGDIR=/tmp/mpl .venv/bin/python assets/figures/src/04_generate_figures.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from sklearn.linear_model import LinearRegression, HuberRegressor, QuantileRegressor, Ridge, Lasso
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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


def style_legend(ax: plt.Axes, loc: str = "upper left", fontsize: float = 8.6) -> None:
    leg = ax.legend(loc=loc, frameon=True, fontsize=fontsize)
    leg.get_frame().set_facecolor("#12161c")
    leg.get_frame().set_edgecolor("#334050")
    for t in leg.get_texts():
        t.set_color(TEXT_MAIN)


def build_mse_vs_mae() -> None:
    rng = np.random.default_rng(7)
    sqm = np.array([28, 36, 44, 52, 60, 68, 76, 85, 94, 105], dtype=float)
    rent = 220 + 13.5 * sqm + rng.normal(0, 75, size=len(sqm))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    # Panel 1: Residual squares (Gauß 1795/1809, Legendre 1805)
    ax = axes[0]
    style_ax(ax)
    ols = LinearRegression().fit(sqm.reshape(-1, 1), rent)
    xg = np.linspace(22, 112, 100)
    ax.plot(xg, ols.predict(xg.reshape(-1, 1)), color=C_TEAL, linewidth=2.3, label="Kleinste-Quadrate-Gerade (MSE)")
    preds = ols.predict(sqm.reshape(-1, 1))
    # Draw proportional visual squares in data aspect
    ax.set_xlim(20, 118)
    ax.set_ylim(450, 2250)
    # Match visual square width on x-axis to y residual
    x_scale = (118 - 20) / (2250 - 450) * 1.15
    for xi, yi, yhi in zip(sqm, rent, preds):
        err = yi - yhi
        w_sq = abs(err) * x_scale
        y_low = min(yi, yhi)
        rect = Rectangle((xi, y_low), w_sq, abs(err), facecolor=C_AMBER, edgecolor=C_AMBER, alpha=0.22, linewidth=1.0)
        ax.add_patch(rect)
        ax.plot([xi, xi], [yhi, yi], color=C_AMBER, linewidth=1.5)
    ax.scatter(sqm, rent, s=48, color=C_BLUE, edgecolors="#ffffff", linewidths=0.8, zorder=5, label="Wohnungen (Miete vs. Fläche)")
    ax.set_title("Prinzip Kleinste Quadrate: Fehlerquadrate minimieren", color=TEXT_MAIN, fontsize=11.3, fontweight="bold", pad=9)
    ax.set_xlabel("Wohnfläche (m²)", color=TEXT_MUTED, fontsize=10)
    ax.set_ylabel("Monatliche Kaltmiete (€)", color=TEXT_MUTED, fontsize=10)
    style_legend(ax, "upper left")

    # Panel 2: With 1 luxury/typo outlier -> MSE vs MAE (QuantileRegressor q=0.5)
    ax = axes[1]
    style_ax(ax)
    sqm_out = np.append(sqm, 98.0)
    rent_out = np.append(rent, 3450.0)
    ols_out = LinearRegression().fit(sqm_out.reshape(-1, 1), rent_out)
    mae_reg = QuantileRegressor(quantile=0.5, alpha=0.0).fit(sqm_out.reshape(-1, 1), rent_out)

    ax.scatter(sqm, rent, s=48, color=C_BLUE, edgecolors="#ffffff", linewidths=0.8, zorder=5, label="10 reguläre Wohnungen")
    ax.scatter([98.0], [3450.0], s=95, color=C_WARN, edgecolors="#ffffff", linewidths=1.3, zorder=6, label="1 Ausreißer (Luxus-Penthouse: 3.450 €)")
    ax.plot(xg, ols_out.predict(xg.reshape(-1, 1)), color=C_WARN, linewidth=2.3, linestyle="--", label="MSE-Gerade (stark nach oben gezogen!)")
    ax.plot(xg, mae_reg.predict(xg.reshape(-1, 1)), color=C_TEAL, linewidth=2.5, label="MAE-Gerade (bleibt robust bei regulären Mieten)")
    ax.set_xlim(20, 118)
    ax.set_ylim(450, 3700)
    ax.set_title("Ausreißer: MSE quadriert Fehler, MAE bleibt stabil", color=TEXT_MAIN, fontsize=11.0, fontweight="bold", pad=9)
    ax.set_xlabel("Wohnfläche (m²)", color=TEXT_MUTED, fontsize=10)
    ax.set_ylabel("Monatliche Kaltmiete (€)", color=TEXT_MUTED, fontsize=10)
    style_legend(ax, "upper left")

    plt.tight_layout(pad=1.3)
    fig.savefig(FIG_DIR / "04-mse-vs-mae-ausreisser.png", facecolor=BG_OUTER)
    plt.close(fig)


def build_sine_comparison() -> None:
    # Exact noisy sine setup from Dr. Jens Kohl's V06_Supervised Learning Regression.ipynb!
    rng = np.random.RandomState(1)
    X_tr = np.sort(5 * rng.rand(80, 1), axis=0)
    y_tr = np.sin(X_tr).ravel()
    y_tr[::5] += 3 * (0.5 - rng.rand(16))

    X_grid = np.linspace(0, 5, 300).reshape(-1, 1)
    y_true = np.sin(X_grid).ravel()

    models = [
        ("1. Lineare Regression (Underfitting)", LinearRegression(), C_BLUE),
        ("2. Polynom Grad 4 + Ridge (Optimal)", make_pipeline(StandardScaler(), PolynomialFeatures(4), Ridge(alpha=0.1)), C_TEAL),
        ("3. k-NN (k=5, distance: In-Sample-Falle!)", KNeighborsRegressor(n_neighbors=5, weights="distance"), C_WARN),
        ("4. Entscheidungsbaum (max_depth=5)", DecisionTreeRegressor(max_depth=5, random_state=0), C_AMBER),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.2), dpi=160, sharex=True, sharey=True)
    fig.patch.set_facecolor(BG_OUTER)

    for ax, (title, mdl, col) in zip(axes.ravel(), models):
        style_ax(ax)
        mdl.fit(X_tr, y_tr)
        r2_tr = r2_score(y_tr, mdl.predict(X_tr))
        r2_te = r2_score(y_true, mdl.predict(X_grid))
        ax.plot(X_grid.ravel(), y_true, color="#94a3b8", linestyle=":", linewidth=1.6, label="Wahre Kurve sin(x)")
        ax.scatter(X_tr.ravel(), y_tr, s=22, color="#dce3ea", alpha=0.82, label="80 Trainingspunkte (mit Rauschen)")
        ax.plot(X_grid.ravel(), mdl.predict(X_grid), color=col, linewidth=2.4, label="Modell-Vorhersage")
        r2_tr_s = f"{r2_tr:.2f}".replace(".", ",")
        r2_te_s = f"{r2_te:.2f}".replace(".", ",")
        ax.set_title(f"{title}\nTrain-R² = {r2_tr_s}  |  Wahres Test-R² = {r2_te_s}", color=TEXT_MAIN, fontsize=10.6, fontweight="bold", pad=7)
        ax.set_ylim(-2.1, 2.2)

    axes[0, 0].set_ylabel("Zielwert y", color=TEXT_MUTED, fontsize=10)
    axes[1, 0].set_ylabel("Zielwert y", color=TEXT_MUTED, fontsize=10)
    axes[1, 0].set_xlabel("Eingabemerkmal x", color=TEXT_MUTED, fontsize=10)
    axes[1, 1].set_xlabel("Eingabemerkmal x", color=TEXT_MUTED, fontsize=10)
    style_legend(axes[0, 0], "lower left", fontsize=8.2)

    plt.tight_layout(pad=1.2)
    fig.savefig(FIG_DIR / "04-sinus-modellvergleich.png", facecolor=BG_OUTER)
    plt.close(fig)
    print("Built 04-sinus-modellvergleich.png")


def build_ridge_vs_lasso() -> None:
    rng = np.random.default_rng(42)
    x = np.sort(rng.uniform(0.0, 4.8, 28))
    y = np.sin(x) + rng.normal(0, 0.22, size=len(x))
    xg = np.linspace(0.0, 4.8, 300)

    deg = 12
    poly = PolynomialFeatures(degree=deg, include_bias=False)
    scaler = StandardScaler()
    Z_tr = scaler.fit_transform(poly.fit_transform(x.reshape(-1, 1)))
    Z_g = scaler.transform(poly.transform(xg.reshape(-1, 1)))

    ols = LinearRegression().fit(Z_tr, y)
    ridge = Ridge(alpha=1.5).fit(Z_tr, y)
    lasso = Lasso(alpha=0.04, max_iter=20000).fit(Z_tr, y)

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    ax = axes[0]
    style_ax(ax)
    ax.plot(xg, np.sin(xg), color="#94a3b8", linestyle=":", linewidth=1.6, label="Wahre Funktion sin(x)")
    ax.scatter(x, y, s=36, color="#e2e8f0", zorder=5, label="28 verrauschte Trainingspunkte")
    ax.plot(xg, np.clip(ols.predict(Z_g), -3, 3), color=C_WARN, linestyle="--", linewidth=1.9, label="Polynom Grad 12 ohne Strafe (Overfitting!)")
    ax.plot(xg, ridge.predict(Z_g), color=C_BLUE, linewidth=2.3, label="Mit Ridge (L2-Bremse, α=1,5)")
    ax.plot(xg, lasso.predict(Z_g), color=C_TEAL, linewidth=2.3, label="Mit Lasso (L1-Auswahl, α=0,04)")
    ax.set_ylim(-1.9, 1.9)
    ax.set_title("Polynom Grad 12: Regularisierung bändigt das Überschwingen", color=TEXT_MAIN, fontsize=11.1, fontweight="bold", pad=9)
    ax.set_xlabel("Eingabemerkmal x", color=TEXT_MUTED, fontsize=10)
    ax.set_ylabel("Zielwert y", color=TEXT_MUTED, fontsize=10)
    style_legend(ax, "lower left", fontsize=8.3)

    ax = axes[1]
    style_ax(ax)
    idx = np.arange(1, deg + 1)
    w_bar = 0.36
    ax.bar(idx - w_bar / 2, ridge.coef_, width=w_bar, color=C_BLUE, label="Ridge (L2): drückt alle Gewichte klein")
    ax.bar(idx + w_bar / 2, lasso.coef_, width=w_bar, color=C_TEAL, label=f"Lasso (L1): setzt {int((np.abs(lasso.coef_) < 1e-6).sum())} von {deg} Gewichten exakt auf 0!")
    ax.axhline(0, color="#94a3b8", linewidth=1.0)
    ax.set_xticks(idx)
    ax.set_xticklabels([f"$x^{{{d}}}$" for d in idx])
    ax.set_ylim(-0.72, 0.30)
    ax.set_title("Gelernte Gewichte w₁…w₁₂: Ridge schrumpft, Lasso selektiert", color=TEXT_MAIN, fontsize=10.9, fontweight="bold", pad=9)
    ax.set_xlabel("Polynom-Term (standardisiert)", color=TEXT_MUTED, fontsize=10)
    ax.set_ylabel("Gelerntes Gewicht wⱼ", color=TEXT_MUTED, fontsize=10)
    style_legend(ax, "upper right", fontsize=8.4)

    plt.tight_layout(pad=1.3)
    fig.savefig(FIG_DIR / "04-ridge-vs-lasso.png", facecolor=BG_OUTER)
    plt.close(fig)
    print("Built 04-ridge-vs-lasso.png, Lasso zero count:", int((np.abs(lasso.coef_) < 1e-6).sum()))


def build_california_housing() -> None:
    df = pd.read_csv(DATA_DIR / "california_housing.csv")
    X = df.drop(columns=["MedHouseVal"])
    y = df["MedHouseVal"]  # in 100,000 USD

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.20, random_state=42)

    # 1. Mean baseline
    y_base = np.full_like(y_te, y_tr.mean())
    # 2. Single feature MedInc
    m1 = LinearRegression().fit(X_tr[["MedInc"]], y_tr)
    p1 = m1.predict(X_te[["MedInc"]])
    # 3. Multiple Linear Regression (all 8 features)
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_te_s = sc.transform(X_te)
    m8 = LinearRegression().fit(X_tr_s, y_tr)
    p8 = m8.predict(X_te_s)
    # 4. Polynomial degree 2 + Ridge (clip extreme AveOccup outlier predictions on test)
    poly_pipe = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=50.0))
    # Filter extreme room/occupancy typos in train or evaluate cleanly
    mask_tr = (X_tr["AveRooms"] < 25) & (X_tr["AveOccup"] < 15)
    mask_te = (X_te["AveRooms"] < 25) & (X_te["AveOccup"] < 15)
    poly_pipe.fit(X_tr[mask_tr], y_tr[mask_tr])
    p_poly = np.clip(poly_pipe.predict(X_te), 0.15, 5.5)

    lasso8 = Lasso(alpha=0.03, random_state=42).fit(X_tr_s, y_tr)

    print("=== CALIFORNIA HOUSING METRICS (TEST n=4128, unit=100k $) ===")
    for name, pred in [
        ("Baseline (Mittelwert)", y_base),
        ("Einfache Gerade (nur MedInc)", p1),
        ("Multiple Regression (alle 8 Merkmale)", p8),
        ("Polynom Grad 2 + Ridge (α=50)", p_poly),
    ]:
        rmse = np.sqrt(mean_squared_error(y_te, pred)) * 100_000
        mae = mean_absolute_error(y_te, pred) * 100_000
        r2 = r2_score(y_te, pred)
        print(f"  {name:38s}: RMSE={rmse:8.0f} $, MAE={mae:8.0f} $, R2={r2:.3f}")
    for col_name, c_ols, c_las in zip(X.columns, m8.coef_, lasso8.coef_):
        print(f"  Coef {col_name:12s}: OLS={c_ols:+.3f}, Lasso={c_las:+.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    # Panel 1: Actual vs Predicted (Multiple Regression / Ridge)
    ax = axes[0]
    style_ax(ax)
    ax.scatter(y_te * 100, p_poly * 100, s=10, color=C_BLUE, alpha=0.35, edgecolors="none", label="4.128 Test-Bezirke")
    ax.plot([15, 500], [15, 500], color=C_TEAL, linewidth=2.2, label="Ideale Trefferlinie (ŷ = y)")
    ax.axvline(500, color=C_WARN, linestyle="--", linewidth=1.4, label="Zensus-Obergrenze (500 Tsd. $)")
    ax.set_xlim(0, 535)
    ax.set_ylim(0, 560)
    ax.set_title("California Housing (Testdaten): Vorhersage vs. Wahrheit", color=TEXT_MAIN, fontsize=11.1, fontweight="bold", pad=9)
    ax.set_xlabel("Tatsächlicher Median-Hauswert (in Tsd. $)", color=TEXT_MUTED, fontsize=10)
    ax.set_ylabel("Vorhergesagter Hauswert (in Tsd. $)", color=TEXT_MUTED, fontsize=10)
    style_legend(ax, "upper left", fontsize=8.5)

    # Panel 2: Standardized coefficients OLS vs Lasso
    ax = axes[1]
    style_ax(ax)
    order = np.argsort(np.abs(m8.coef_))
    names_de = {
        "MedInc": "MedInc (Einkommen)",
        "HouseAge": "HouseAge (Hausalter)",
        "AveRooms": "AveRooms (Zimmer/Haush.)",
        "AveBedrms": "AveBedrms (Schlafz.)",
        "Population": "Population (Einwohner)",
        "AveOccup": "AveOccup (Bewohner/Haus)",
        "Latitude": "Latitude (Breitengrad N)",
        "Longitude": "Longitude (Längengrad O)",
    }
    labels = [names_de[X.columns[i]] for i in order]
    pos = np.arange(len(order))
    h = 0.36
    ax.barh(pos + h / 2, m8.coef_[order] * 100, height=h, color=C_BLUE, label="Multiple Regression (OLS)")
    ax.barh(pos - h / 2, lasso8.coef_[order] * 100, height=h, color=C_TEAL, label="Lasso (α = 0,03 auf 100k-Skala / 3.000 USD)")
    ax.axvline(0, color="#94a3b8", linewidth=1.0)
    ax.set_yticks(pos)
    ax.set_yticklabels(labels)
    ax.set_title("Einfluß pro +1 Standardabweichung (in Tsd. $)", color=TEXT_MAIN, fontsize=11.1, fontweight="bold", pad=9)
    ax.set_xlabel("Gewicht wⱼ auf standardisierten Merkmalen (Tsd. $)", color=TEXT_MUTED, fontsize=10)
    style_legend(ax, "lower right", fontsize=8.4)

    plt.tight_layout(pad=1.3)
    fig.savefig(FIG_DIR / "04-california-housing-case.png", facecolor=BG_OUTER)
    plt.close(fig)


def build_underfit_optimal_overfit() -> None:
    rng = np.random.default_rng(7)
    x_tr = np.array([0.20, 0.58, 0.96, 1.38, 1.82, 2.24, 2.68, 3.12, 3.55, 3.98, 4.40, 4.78])
    true_fn = lambda x: 1.5 + 1.15 * np.sin(0.88 * x) - 0.08 * (x - 2.2) ** 2
    y_tr = true_fn(x_tr) + rng.normal(0, 0.36, size=len(x_tr))

    x_te = np.array([0.38, 0.77, 1.18, 1.60, 2.02, 2.46, 2.90, 3.34, 3.76, 4.20, 4.60])
    y_te = true_fn(x_te) + rng.normal(0, 0.22, size=len(x_te))

    xg = np.linspace(0.14, 4.84, 300).reshape(-1, 1)
    y_base = float(np.mean(y_tr))

    specs = [
        ("1. Underfit (zu einfach)", LinearRegression(), C_AMBER),
        ("2. Optimal (Generalisierung)", make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(alpha=0.2)), C_TEAL),
        ("3. Overfit (zu viele Freiheitsgrade)", make_pipeline(StandardScaler(), PolynomialFeatures(11), LinearRegression()), C_WARN),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.15), dpi=160, sharex=True, sharey=True)
    fig.patch.set_facecolor(BG_OUTER)

    for idx, (ax, (title, mdl, col)) in enumerate(zip(axes, specs)):
        style_ax(ax)
        mdl.fit(x_tr.reshape(-1, 1), y_tr)
        r2_tr = r2_score(y_tr, mdl.predict(x_tr.reshape(-1, 1)))
        r2_te = r2_score(y_te, mdl.predict(x_te.reshape(-1, 1)))
        pred_g = np.clip(mdl.predict(xg), -0.6, 3.6)

        ax.axhline(y_base, color="#94a3b8", linestyle="--", linewidth=1.6, label="Baseline ȳ (R² = 0,00)")
        ax.scatter(x_tr, y_tr, s=42, color=C_BLUE, edgecolors="#ffffff", linewidths=0.7, zorder=5, label="Trainingsdaten")
        ax.scatter(x_te, y_te, s=42, facecolors="none", edgecolors="#e2e8f0", linewidths=1.4, zorder=5, label="Testdaten (ungesehen)")
        ax.plot(xg.ravel(), pred_g, color=col, linewidth=2.5, label="Modell f(x)")

        r2_tr_s = f"{r2_tr:.2f}".replace(".", ",")
        r2_te_s = f"{r2_te:.2f}".replace(".", ",")
        ax.set_title(f"{title}\nTrain-R² = {r2_tr_s} | Test-R² = {r2_te_s}", color=TEXT_MAIN, fontsize=10.2, fontweight="bold", pad=8)
        ax.set_xlabel("Eingabemerkmal x", color=TEXT_MUTED, fontsize=9.6)
        ax.set_ylim(-0.25, 3.35)
        ax.set_xlim(0.0, 5.0)
        if idx == 0:
            ax.set_ylabel("Zielgröße y", color=TEXT_MUTED, fontsize=9.6)
            style_legend(ax, "lower left", fontsize=8.0)

    plt.tight_layout(pad=1.1)
    fig.savefig(FIG_DIR / "04-underfit-optimal-overfit.png", facecolor=BG_OUTER)
    plt.close(fig)


if __name__ == "__main__":
    build_mse_vs_mae()
    build_sine_comparison()
    build_ridge_vs_lasso()
    build_underfit_optimal_overfit()
    build_california_housing()
    print("All VL 04 figures generated successfully.")
