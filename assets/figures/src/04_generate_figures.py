#!/usr/bin/env python3
"""Reproduzierbares Grafik-Skript für Vorlesung 04 / Reproducible figure script for Lecture 04 (DE & EN).

Generates all 5 concept and real-data figures for Chapter 04:
1. 04-mse-vs-mae-ausreisser.png (Residual squares & robustness of MAE vs. MSE)
2. 04-sinus-modellvergleich.png (Noisy sine curve with Train vs. True Test R²)
3. 04-ridge-vs-lasso.png (Polynomial overfitting & Ridge L2 vs. Lasso L1 weights)
4. 04-underfit-optimal-overfit.png (Underfit, optimal generalization, and overfit vs. mean baseline)
5. 04-california-housing-case.png (California Housing test predictions & standardized coefficients)

Usage:
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python assets/figures/src/04_generate_figures.py --lang all
"""
import argparse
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

LABELS = {
    "de": {
        "dec": ",",
        "mse_line": "Kleinste-Quadrate-Gerade (MSE)",
        "apts": "Wohnungen (Miete vs. Fläche)",
        "mse_title1": "Prinzip Kleinste Quadrate: Fehlerquadrate minimieren",
        "sqm_x": "Wohnfläche (m²)",
        "rent_y": "Monatliche Kaltmiete (€)",
        "reg_apts": "10 reguläre Wohnungen",
        "outlier_apt": "1 Ausreißer (Luxus-Penthouse: 3.450 €)",
        "mse_out": "MSE-Gerade (stark nach oben gezogen!)",
        "mae_out": "MAE-Gerade (bleibt robust bei regulären Mieten)",
        "mse_title2": "Ausreißer: MSE quadriert Fehler, MAE bleibt stabil",
        "sine_models": [
            "1. Lineare Regression (Underfitting)",
            "2. Polynom Grad 4 + Ridge (Optimal)",
            "3. k-NN (k=5, distance: In-Sample-Falle!)",
            "4. Entscheidungsbaum (max_depth=5)",
        ],
        "true_curve": "Wahre Kurve sin(x)",
        "train_pts_80": "80 Trainingspunkte (mit Rauschen)",
        "model_pred": "Modell-Vorhersage",
        "sine_sub": lambda tr, te: f"Train-R² = {tr}  |  Wahres Test-R² = {te}",
        "target_y": "Zielwert y",
        "feature_x": "Eingabemerkmal x",
        "true_fn": "Wahre Funktion sin(x)",
        "train_pts_28": "28 verrauschte Trainingspunkte",
        "poly12_raw": "Polynom Grad 12 ohne Strafe (Overfitting!)",
        "ridge_lbl": "Mit Ridge (L2-Bremse, α=1,5)",
        "lasso_lbl": "Mit Lasso (L1-Auswahl, α=0,04)",
        "ridge_title1": "Polynom Grad 12: Regularisierung bändigt das Überschwingen",
        "ridge_bar": "Ridge (L2): drückt alle Gewichte klein",
        "lasso_bar": lambda z, d: f"Lasso (L1): setzt {z} von {d} Gewichten exakt auf 0!",
        "ridge_title2": "Gelernte Gewichte w₁…w₁₂: Ridge schrumpft, Lasso selektiert",
        "poly_x": "Polynom-Term (standardisiert)",
        "weight_y": "Gelerntes Gewicht wⱼ",
        "ca_test_pts": "4.128 Test-Bezirke",
        "ca_ideal": "Ideale Trefferlinie (ŷ = y)",
        "ca_cap": "Zensus-Obergrenze (500 Tsd. $)",
        "ca_title1": "California Housing (Testdaten): Vorhersage vs. Wahrheit",
        "ca_x1": "Tatsächlicher Median-Hauswert (in Tsd. $)",
        "ca_y1": "Vorhergesagter Hauswert (in Tsd. $)",
        "ca_names": {
            "MedInc": "MedInc (Einkommen)",
            "HouseAge": "HouseAge (Hausalter)",
            "AveRooms": "AveRooms (Zimmer/Haush.)",
            "AveBedrms": "AveBedrms (Schlafz.)",
            "Population": "Population (Einwohner)",
            "AveOccup": "AveOccup (Bewohner/Haus)",
            "Latitude": "Latitude (Breitengrad N)",
            "Longitude": "Longitude (Längengrad O)",
        },
        "ca_ols": "Multiple Regression (OLS)",
        "ca_lasso": "Lasso (α = 0,03 auf 100k-Skala / 3.000 USD)",
        "ca_title2": "Einfluß pro +1 Standardabweichung (in Tsd. $)",
        "ca_x2": "Gewicht wⱼ auf standardisierten Merkmalen (Tsd. $)",
        "uo_specs": [
            "1. Underfit (zu einfach)",
            "2. Optimal (Generalisierung)",
            "3. Overfit (zu viele Freiheitsgrade)",
        ],
        "uo_base": "Baseline ȳ (R² = 0,00)",
        "uo_train": "Trainingsdaten",
        "uo_test": "Testdaten (ungesehen)",
        "uo_model": "Modell f(x)",
        "uo_sub": lambda tr, te: f"Train-R² = {tr} | Test-R² = {te}",
        "uo_y": "Zielgröße y",
    },
    "en": {
        "dec": ".",
        "mse_line": "Least-Squares Line (MSE)",
        "apts": "Apartments (Rent vs. Area)",
        "mse_title1": "Least Squares Principle: Minimize Squared Residuals",
        "sqm_x": "Floor Area (m²)",
        "rent_y": "Monthly Net Rent (€)",
        "reg_apts": "10 regular apartments",
        "outlier_apt": "1 outlier (luxury penthouse: €3,450)",
        "mse_out": "MSE line (pulled sharply upward!)",
        "mae_out": "MAE line (stays robust on regular rents)",
        "mse_title2": "Outlier Impact: MSE Squares Errors, MAE Stays Stable",
        "sine_models": [
            "1. Linear Regression (Underfitting)",
            "2. Polynomial Degree 4 + Ridge (Optimal)",
            "3. k-NN (k=5, distance: In-Sample Trap!)",
            "4. Decision Tree (max_depth=5)",
        ],
        "true_curve": "True curve sin(x)",
        "train_pts_80": "80 training points (with noise)",
        "model_pred": "Model prediction",
        "sine_sub": lambda tr, te: f"Train R² = {tr}  |  True Test R² = {te}",
        "target_y": "Target y",
        "feature_x": "Input feature x",
        "true_fn": "True function sin(x)",
        "train_pts_28": "28 noisy training points",
        "poly12_raw": "Degree-12 polynomial, no penalty (Overfitting!)",
        "ridge_lbl": "With Ridge (L2 penalty, α=1.5)",
        "lasso_lbl": "With Lasso (L1 selection, α=0.04)",
        "ridge_title1": "Degree-12 Polynomial: Regularization Tames Overshooting",
        "ridge_bar": "Ridge (L2): shrinks all weights smoothly",
        "lasso_bar": lambda z, d: f"Lasso (L1): sets {z} of {d} weights to exact 0!",
        "ridge_title2": "Learned Weights w₁…w₁₂: Ridge Shrinks, Lasso Selects",
        "poly_x": "Polynomial term (standardized)",
        "weight_y": "Learned weight wⱼ",
        "ca_test_pts": "4,128 test districts",
        "ca_ideal": "Ideal prediction line (ŷ = y)",
        "ca_cap": "Census cap ($500k)",
        "ca_title1": "California Housing (Test Set): Predicted vs. Actual",
        "ca_x1": "Actual Median House Value ($1,000s)",
        "ca_y1": "Predicted House Value ($1,000s)",
        "ca_names": {
            "MedInc": "MedInc (Income)",
            "HouseAge": "HouseAge (Building Age)",
            "AveRooms": "AveRooms (Rooms/HH)",
            "AveBedrms": "AveBedrms (Bedrooms)",
            "Population": "Population (Residents)",
            "AveOccup": "AveOccup (Occup./HH)",
            "Latitude": "Latitude (° North)",
            "Longitude": "Longitude (° East)",
        },
        "ca_ols": "Multiple Regression (OLS)",
        "ca_lasso": "Lasso (α = 0.03 on 100k scale / 3,000 USD)",
        "ca_title2": "Effect per +1 Standard Deviation ($1,000s)",
        "ca_x2": "Weight wⱼ on standardized features ($1,000s)",
        "uo_specs": [
            "1. Underfit (too simple)",
            "2. Optimal (generalization)",
            "3. Overfit (too many degrees of freedom)",
        ],
        "uo_base": "Baseline ȳ (R² = 0.00)",
        "uo_train": "Training data",
        "uo_test": "Test data (unseen)",
        "uo_model": "Model f(x)",
        "uo_sub": lambda tr, te: f"Train R² = {tr} | Test R² = {te}",
        "uo_y": "Target y",
    },
}


def fmt_num(val: float, lang: str, decimals: int = 2) -> str:
    s = f"{val:.{decimals}f}"
    return s.replace(".", ",") if lang == "de" else s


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


def style_legend(ax: plt.Axes, loc: str = "upper left", fontsize: float = 8.6) -> None:
    leg = ax.legend(loc=loc, frameon=True, fontsize=fontsize)
    leg.get_frame().set_facecolor("#12161c")
    leg.get_frame().set_edgecolor("#334050")
    for t in leg.get_texts():
        t.set_color(TEXT_MAIN)


def build_mse_vs_mae(lang: str = "de") -> None:
    lbl = LABELS[lang]
    rng = np.random.default_rng(7)
    sqm = np.array([28, 36, 44, 52, 60, 68, 76, 85, 94, 105], dtype=float)
    rent = 220 + 13.5 * sqm + rng.normal(0, 75, size=len(sqm))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.9), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    # Panel 1: Residual squares (Gauss 1795/1809, Legendre 1805)
    ax = axes[0]
    style_ax(ax)
    ols = LinearRegression().fit(sqm.reshape(-1, 1), rent)
    xg = np.linspace(22, 112, 100)
    ax.plot(xg, ols.predict(xg.reshape(-1, 1)), color=C_TEAL, linewidth=2.3, label=lbl["mse_line"])
    preds = ols.predict(sqm.reshape(-1, 1))
    ax.set_xlim(20, 118)
    ax.set_ylim(450, 2250)
    x_scale = (118 - 20) / (2250 - 450) * 1.15
    for xi, yi, yhi in zip(sqm, rent, preds):
        err = yi - yhi
        w_sq = abs(err) * x_scale
        y_low = min(yi, yhi)
        rect = Rectangle((xi, y_low), w_sq, abs(err), facecolor=C_AMBER, edgecolor=C_AMBER, alpha=0.22, linewidth=1.0)
        ax.add_patch(rect)
        ax.plot([xi, xi], [yhi, yi], color=C_AMBER, linewidth=1.5)
    ax.scatter(sqm, rent, s=48, color=C_BLUE, edgecolors="#ffffff", linewidths=0.8, zorder=5, label=lbl["apts"])
    ax.set_title(lbl["mse_title1"], color=TEXT_MAIN, fontsize=11.3, fontweight="bold", pad=9)
    ax.set_xlabel(lbl["sqm_x"], color=TEXT_MUTED, fontsize=10)
    ax.set_ylabel(lbl["rent_y"], color=TEXT_MUTED, fontsize=10)
    style_legend(ax, "upper left")

    # Panel 2: With 1 luxury/typo outlier -> MSE vs MAE (QuantileRegressor q=0.5)
    ax = axes[1]
    style_ax(ax)
    sqm_out = np.append(sqm, 98.0)
    rent_out = np.append(rent, 3450.0)
    ols_out = LinearRegression().fit(sqm_out.reshape(-1, 1), rent_out)
    mae_reg = QuantileRegressor(quantile=0.5, alpha=0.0).fit(sqm_out.reshape(-1, 1), rent_out)

    ax.scatter(sqm, rent, s=48, color=C_BLUE, edgecolors="#ffffff", linewidths=0.8, zorder=5, label=lbl["reg_apts"])
    ax.scatter([98.0], [3450.0], s=95, color=C_WARN, edgecolors="#ffffff", linewidths=1.3, zorder=6, label=lbl["outlier_apt"])
    ax.plot(xg, ols_out.predict(xg.reshape(-1, 1)), color=C_WARN, linewidth=2.3, linestyle="--", label=lbl["mse_out"])
    ax.plot(xg, mae_reg.predict(xg.reshape(-1, 1)), color=C_TEAL, linewidth=2.5, label=lbl["mae_out"])
    ax.set_xlim(20, 118)
    ax.set_ylim(450, 3700)
    ax.set_title(lbl["mse_title2"], color=TEXT_MAIN, fontsize=11.0, fontweight="bold", pad=9)
    ax.set_xlabel(lbl["sqm_x"], color=TEXT_MUTED, fontsize=10)
    ax.set_ylabel(lbl["rent_y"], color=TEXT_MUTED, fontsize=10)
    style_legend(ax, "upper left")

    plt.tight_layout(pad=1.3)
    out_path = out_dir_for(lang) / "04-mse-vs-mae-ausreisser.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path}")


def build_sine_comparison(lang: str = "de") -> None:
    lbl = LABELS[lang]
    # Exact noisy sine setup from Dr. Jens Kohl's V06_Supervised Learning Regression.ipynb
    rng = np.random.RandomState(1)
    X_tr = np.sort(5 * rng.rand(80, 1), axis=0)
    y_tr = np.sin(X_tr).ravel()
    y_tr[::5] += 3 * (0.5 - rng.rand(16))

    X_grid = np.linspace(0, 5, 300).reshape(-1, 1)
    y_true = np.sin(X_grid).ravel()

    models = [
        (lbl["sine_models"][0], LinearRegression(), C_BLUE),
        (lbl["sine_models"][1], make_pipeline(StandardScaler(), PolynomialFeatures(4), Ridge(alpha=0.1)), C_TEAL),
        (lbl["sine_models"][2], KNeighborsRegressor(n_neighbors=5, weights="distance"), C_WARN),
        (lbl["sine_models"][3], DecisionTreeRegressor(max_depth=5, random_state=0), C_AMBER),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.2), dpi=160, sharex=True, sharey=True)
    fig.patch.set_facecolor(BG_OUTER)

    for ax, (title, mdl, col) in zip(axes.ravel(), models):
        style_ax(ax)
        mdl.fit(X_tr, y_tr)
        r2_tr = r2_score(y_tr, mdl.predict(X_tr))
        r2_te = r2_score(y_true, mdl.predict(X_grid))
        ax.plot(X_grid.ravel(), y_true, color="#94a3b8", linestyle=":", linewidth=1.6, label=lbl["true_curve"])
        ax.scatter(X_tr.ravel(), y_tr, s=22, color="#dce3ea", alpha=0.82, label=lbl["train_pts_80"])
        ax.plot(X_grid.ravel(), mdl.predict(X_grid), color=col, linewidth=2.4, label=lbl["model_pred"])
        r2_tr_s = fmt_num(r2_tr, lang, 2)
        r2_te_s = fmt_num(r2_te, lang, 2)
        ax.set_title(f"{title}\n{lbl['sine_sub'](r2_tr_s, r2_te_s)}", color=TEXT_MAIN, fontsize=10.6, fontweight="bold", pad=7)
        ax.set_ylim(-2.1, 2.2)

    axes[0, 0].set_ylabel(lbl["target_y"], color=TEXT_MUTED, fontsize=10)
    axes[1, 0].set_ylabel(lbl["target_y"], color=TEXT_MUTED, fontsize=10)
    axes[1, 0].set_xlabel(lbl["feature_x"], color=TEXT_MUTED, fontsize=10)
    axes[1, 1].set_xlabel(lbl["feature_x"], color=TEXT_MUTED, fontsize=10)
    style_legend(axes[0, 0], "lower left", fontsize=8.2)

    plt.tight_layout(pad=1.2)
    out_path = out_dir_for(lang) / "04-sinus-modellvergleich.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path}")


def build_ridge_vs_lasso(lang: str = "de") -> None:
    lbl = LABELS[lang]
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
    ax.plot(xg, np.sin(xg), color="#94a3b8", linestyle=":", linewidth=1.6, label=lbl["true_fn"])
    ax.scatter(x, y, s=36, color="#e2e8f0", zorder=5, label=lbl["train_pts_28"])
    ax.plot(xg, np.clip(ols.predict(Z_g), -3, 3), color=C_WARN, linestyle="--", linewidth=1.9, label=lbl["poly12_raw"])
    ax.plot(xg, ridge.predict(Z_g), color=C_BLUE, linewidth=2.3, label=lbl["ridge_lbl"])
    ax.plot(xg, lasso.predict(Z_g), color=C_TEAL, linewidth=2.3, label=lbl["lasso_lbl"])
    ax.set_ylim(-1.9, 1.9)
    ax.set_title(lbl["ridge_title1"], color=TEXT_MAIN, fontsize=11.1, fontweight="bold", pad=9)
    ax.set_xlabel(lbl["feature_x"], color=TEXT_MUTED, fontsize=10)
    ax.set_ylabel(lbl["target_y"], color=TEXT_MUTED, fontsize=10)
    style_legend(ax, "lower left", fontsize=8.3)

    ax = axes[1]
    style_ax(ax)
    idx = np.arange(1, deg + 1)
    w_bar = 0.36
    zero_count = int((np.abs(lasso.coef_) < 1e-6).sum())
    ax.bar(idx - w_bar / 2, ridge.coef_, width=w_bar, color=C_BLUE, label=lbl["ridge_bar"])
    ax.bar(idx + w_bar / 2, lasso.coef_, width=w_bar, color=C_TEAL, label=lbl["lasso_bar"](zero_count, deg))
    ax.axhline(0, color="#94a3b8", linewidth=1.0)
    ax.set_xticks(idx)
    ax.set_xticklabels([f"$x^{{{d}}}$" for d in idx])
    ax.set_ylim(-0.72, 0.30)
    ax.set_title(lbl["ridge_title2"], color=TEXT_MAIN, fontsize=10.9, fontweight="bold", pad=9)
    ax.set_xlabel(lbl["poly_x"], color=TEXT_MUTED, fontsize=10)
    ax.set_ylabel(lbl["weight_y"], color=TEXT_MUTED, fontsize=10)
    style_legend(ax, "upper right", fontsize=8.4)

    plt.tight_layout(pad=1.3)
    out_path = out_dir_for(lang) / "04-ridge-vs-lasso.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path} (Lasso zero count: {zero_count})")


def build_california_housing(lang: str = "de") -> None:
    lbl = LABELS[lang]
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
    mask_tr = (X_tr["AveRooms"] < 25) & (X_tr["AveOccup"] < 15)
    poly_pipe.fit(X_tr[mask_tr], y_tr[mask_tr])
    p_poly = np.clip(poly_pipe.predict(X_te), 0.15, 5.5)

    lasso8 = Lasso(alpha=0.03, random_state=42).fit(X_tr_s, y_tr)

    if lang == "de":
        print("=== CALIFORNIA HOUSING METRICS (TEST n=4128, unit=100k $) ===")
        for name, pred in [
            ("Baseline (Mean)", y_base),
            ("Simple Line (MedInc only)", p1),
            ("Multiple Regression (all 8 features)", p8),
            ("Polynomial Degree 2 + Ridge (alpha=50)", p_poly),
        ]:
            rmse = np.sqrt(mean_squared_error(y_te, pred)) * 100_000
            mae = mean_absolute_error(y_te, pred) * 100_000
            r2 = r2_score(y_te, pred)
            print(f"  {name:38s}: RMSE={rmse:8.0f} $, MAE={mae:8.0f} $, R2={r2:.3f}")
        for col_name, c_ols, c_las in zip(X.columns, m8.coef_, lasso8.coef_):
            print(f"  Coef {col_name:12s}: OLS={c_ols:+.3f}, Lasso={c_las:+.3f}")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.0), dpi=160)
    fig.patch.set_facecolor(BG_OUTER)

    # Panel 1: Actual vs Predicted (Polynomial + Ridge)
    ax = axes[0]
    style_ax(ax)
    ax.scatter(y_te * 100, p_poly * 100, s=10, color=C_BLUE, alpha=0.35, edgecolors="none", label=lbl["ca_test_pts"])
    ax.plot([15, 500], [15, 500], color=C_TEAL, linewidth=2.2, label=lbl["ca_ideal"])
    ax.axvline(500, color=C_WARN, linestyle="--", linewidth=1.4, label=lbl["ca_cap"])
    ax.set_xlim(0, 535)
    ax.set_ylim(0, 560)
    ax.set_title(lbl["ca_title1"], color=TEXT_MAIN, fontsize=11.1, fontweight="bold", pad=9)
    ax.set_xlabel(lbl["ca_x1"], color=TEXT_MUTED, fontsize=10)
    ax.set_ylabel(lbl["ca_y1"], color=TEXT_MUTED, fontsize=10)
    style_legend(ax, "upper left", fontsize=8.5)

    # Panel 2: Standardized coefficients OLS vs Lasso
    ax = axes[1]
    style_ax(ax)
    order = np.argsort(np.abs(m8.coef_))
    labels = [lbl["ca_names"][X.columns[i]] for i in order]
    pos = np.arange(len(order))
    h = 0.36
    ax.barh(pos + h / 2, m8.coef_[order] * 100, height=h, color=C_BLUE, label=lbl["ca_ols"])
    ax.barh(pos - h / 2, lasso8.coef_[order] * 100, height=h, color=C_TEAL, label=lbl["ca_lasso"])
    ax.axvline(0, color="#94a3b8", linewidth=1.0)
    ax.set_yticks(pos)
    ax.set_yticklabels(labels)
    ax.set_title(lbl["ca_title2"], color=TEXT_MAIN, fontsize=11.1, fontweight="bold", pad=9)
    ax.set_xlabel(lbl["ca_x2"], color=TEXT_MUTED, fontsize=10)
    style_legend(ax, "lower right", fontsize=8.4)

    plt.tight_layout(pad=1.3)
    out_path = out_dir_for(lang) / "04-california-housing-case.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path}")


def build_underfit_optimal_overfit(lang: str = "de") -> None:
    lbl = LABELS[lang]
    rng = np.random.default_rng(7)
    x_tr = np.array([0.20, 0.58, 0.96, 1.38, 1.82, 2.24, 2.68, 3.12, 3.55, 3.98, 4.40, 4.78])
    true_fn = lambda x: 1.5 + 1.15 * np.sin(0.88 * x) - 0.08 * (x - 2.2) ** 2
    y_tr = true_fn(x_tr) + rng.normal(0, 0.36, size=len(x_tr))

    x_te = np.array([0.38, 0.77, 1.18, 1.60, 2.02, 2.46, 2.90, 3.34, 3.76, 4.20, 4.60])
    y_te = true_fn(x_te) + rng.normal(0, 0.22, size=len(x_te))

    xg = np.linspace(0.14, 4.84, 300).reshape(-1, 1)
    y_base = float(np.mean(y_tr))

    specs = [
        (lbl["uo_specs"][0], LinearRegression(), C_AMBER),
        (lbl["uo_specs"][1], make_pipeline(StandardScaler(), PolynomialFeatures(3), Ridge(alpha=0.2)), C_TEAL),
        (lbl["uo_specs"][2], make_pipeline(StandardScaler(), PolynomialFeatures(11), LinearRegression()), C_WARN),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.15), dpi=160, sharex=True, sharey=True)
    fig.patch.set_facecolor(BG_OUTER)

    for idx, (ax, (title, mdl, col)) in enumerate(zip(axes, specs)):
        style_ax(ax)
        mdl.fit(x_tr.reshape(-1, 1), y_tr)
        r2_tr = r2_score(y_tr, mdl.predict(x_tr.reshape(-1, 1)))
        r2_te = r2_score(y_te, mdl.predict(x_te.reshape(-1, 1)))
        pred_g = np.clip(mdl.predict(xg), -0.6, 3.6)

        ax.axhline(y_base, color="#94a3b8", linestyle="--", linewidth=1.6, label=lbl["uo_base"])
        ax.scatter(x_tr, y_tr, s=42, color=C_BLUE, edgecolors="#ffffff", linewidths=0.7, zorder=5, label=lbl["uo_train"])
        ax.scatter(x_te, y_te, s=42, facecolors="none", edgecolors="#e2e8f0", linewidths=1.4, zorder=5, label=lbl["uo_test"])
        ax.plot(xg.ravel(), pred_g, color=col, linewidth=2.5, label=lbl["uo_model"])

        r2_tr_s = fmt_num(r2_tr, lang, 2)
        r2_te_s = fmt_num(r2_te, lang, 2)
        ax.set_title(f"{title}\n{lbl['uo_sub'](r2_tr_s, r2_te_s)}", color=TEXT_MAIN, fontsize=10.2, fontweight="bold", pad=8)
        ax.set_xlabel(lbl["feature_x"], color=TEXT_MUTED, fontsize=9.6)
        ax.set_ylim(-0.25, 3.35)
        ax.set_xlim(0.0, 5.0)
        if idx == 0:
            ax.set_ylabel(lbl["uo_y"], color=TEXT_MUTED, fontsize=9.6)
            style_legend(ax, "lower left", fontsize=8.0)

    plt.tight_layout(pad=1.1)
    out_path = out_dir_for(lang) / "04-underfit-optimal-overfit.png"
    fig.savefig(out_path, facecolor=BG_OUTER)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Lecture 04 figures (DE / EN).")
    parser.add_argument("--lang", choices=["de", "en", "all"], default="all")
    args = parser.parse_args()
    langs = ["de", "en"] if args.lang == "all" else [args.lang]
    for lang in langs:
        build_mse_vs_mae(lang)
        build_sine_comparison(lang)
        build_ridge_vs_lasso(lang)
        build_underfit_optimal_overfit(lang)
        build_california_housing(lang)
    print(f"All Lecture 04 figures generated successfully for: {', '.join(langs)}.")


if __name__ == "__main__":
    main()
