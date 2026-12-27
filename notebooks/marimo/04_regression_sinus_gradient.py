import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.svm import SVR
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.metrics import mean_squared_error, r2_score

    return (
        DecisionTreeRegressor,
        KNeighborsRegressor,
        LinearRegression,
        PolynomialFeatures,
        Ridge,
        SVR,
        StandardScaler,
        make_pipeline,
        mean_squared_error,
        mo,
        np,
        plt,
        r2_score,
    )


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 04: Regression an der verrauschten Sinuskurve (Modellvergleich)

        Erproben Sie, wie fünf verschiedene Regressionsverfahren dieselben **80 verrauschten
        Trainingspunkte** einer Sinuskurve annähern und warum ein hohes **Train-$R^2$** auf den
        Trainingspunkten noch keine gute Generalisierung auf der wahren Kurve $\\sin(x)$ beweist.
        """
    )
    return


@app.cell
def _(mo):
    model_select = mo.ui.dropdown(
        options={
            "Lineare Regression (OLS)": "linear",
            "Polynom-Regression + Ridge": "poly",
            "k-NN-Regressor": "knn",
            "Entscheidungsbaum-Regressor": "tree",
            "Support Vector Regression (SVR, RBF-Kernel)": "svr",
        },
        value="Polynom-Regression + Ridge",
        label="Modellfamilie",
    )
    degree_slider = mo.ui.slider(start=1, stop=12, step=1, value=4, label="Polynomgrad d")
    alpha_select = mo.ui.dropdown(
        options={
            "0,00 (ohne Strafe)": 0.0,
            "0,01": 0.01,
            "0,10": 0.1,
            "0,50": 0.5,
            "2,00": 2.0,
            "8,00": 8.0,
        },
        value="0,10",
        label="Ridge-Stärke alpha",
    )
    k_slider = mo.ui.slider(start=1, stop=15, step=1, value=5, label="Nachbarn k (k-NN)")
    weight_select = mo.ui.dropdown(
        options={"Gleichgewichtet (uniform)": "uniform", "Abstandsgewichtet (distance)": "distance"},
        value="Abstandsgewichtet (distance)",
        label="k-NN-Gewichtung",
    )
    depth_slider = mo.ui.slider(
        start=1, stop=8, step=1, value=4, label="Baumtiefe max_depth"
    )
    svr_eps_slider = mo.ui.slider(
        start=0.00, stop=0.35, step=0.05, value=0.10, label="SVR-Schlauchbreite epsilon"
    )
    svr_gamma_select = mo.ui.dropdown(
        options={"0,4": 0.4, "1,0": 1.0, "4,0": 4.0, "25,0": 25.0, "120,0": 120.0},
        value="1,0",
        label="SVR Kernel-Schärfe gamma (C = 4,0)",
    )
    mo.vstack(
        [
            mo.hstack([model_select, degree_slider, alpha_select]),
            mo.hstack([k_slider, weight_select, depth_slider]),
            mo.hstack([svr_eps_slider, svr_gamma_select]),
        ]
    )
    return (
        alpha_select,
        degree_slider,
        depth_slider,
        k_slider,
        model_select,
        svr_eps_slider,
        svr_gamma_select,
        weight_select,
    )


@app.cell
def _(
    DecisionTreeRegressor,
    KNeighborsRegressor,
    LinearRegression,
    PolynomialFeatures,
    Ridge,
    SVR,
    StandardScaler,
    alpha_select,
    degree_slider,
    depth_slider,
    k_slider,
    make_pipeline,
    mean_squared_error,
    mo,
    model_select,
    np,
    plt,
    r2_score,
    svr_eps_slider,
    svr_gamma_select,
    weight_select,
):
    rng = np.random.RandomState(1)
    X_train = np.sort(5 * rng.rand(80, 1), axis=0)
    y_train = np.sin(X_train).ravel()
    y_train[::5] += 3 * (0.5 - rng.rand(16))

    X_grid = np.linspace(0, 5, 300).reshape(-1, 1)
    y_true = np.sin(X_grid).ravel()

    kind = model_select.value
    if kind == "linear":
        mdl = LinearRegression()
        label = "Lineare Regression (Gerade)"
    elif kind == "poly":
        d = int(degree_slider.value)
        a = float(alpha_select.value)
        reg = LinearRegression() if a == 0.0 else Ridge(alpha=a)
        mdl = make_pipeline(
            StandardScaler(),
            PolynomialFeatures(d, include_bias=False),
            StandardScaler(),
            reg,
        )
        label = f"Polynom Grad {d} (alpha={a:.2f})"
    elif kind == "knn":
        mdl = KNeighborsRegressor(
            n_neighbors=int(k_slider.value), weights=weight_select.value
        )
        label = f"k-NN (k={k_slider.value}, {weight_select.value})"
    elif kind == "svr":
        eps_val = float(svr_eps_slider.value)
        gamma_val = float(svr_gamma_select.value)
        mdl = make_pipeline(
            StandardScaler(), SVR(kernel="rbf", C=4.0, epsilon=eps_val, gamma=gamma_val)
        )
        label = f"SVR (RBF, C=4,0, gamma={gamma_val:.1f}, eps={eps_val:.2f})"
    else:
        mdl = DecisionTreeRegressor(max_depth=int(depth_slider.value), random_state=0)
        label = f"Entscheidungsbaum (max_depth={depth_slider.value})"

    mdl.fit(X_train, y_train)
    pred_train = mdl.predict(X_train)
    pred_grid = mdl.predict(X_grid)

    r2_tr = float(r2_score(y_train, pred_train))
    r2_te = float(r2_score(y_true, pred_grid))
    rmse_te = float(np.sqrt(mean_squared_error(y_true, pred_grid)))

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    ax.plot(X_grid.ravel(), y_true, ":", color="#64748b", lw=2.0, label="Wahre Funktion sin(x)")
    ax.scatter(
        X_train.ravel(),
        y_train,
        s=26,
        color="#2c5f76",
        alpha=0.8,
        label="80 Trainingspunkte (mit Rauschen)",
    )
    if kind == "svr" and float(svr_eps_slider.value) > 0:
        eps_v = float(svr_eps_slider.value)
        ax.fill_between(
            X_grid.ravel(),
            pred_grid - eps_v,
            pred_grid + eps_v,
            color="#2c7a6b",
            alpha=0.14,
            label=f"SVR-Toleranzschlauch ±{eps_v:.2f}",
        )
    ax.plot(X_grid.ravel(), pred_grid, color="#2c7a6b", lw=2.5, label=label)
    ax.set_ylim(-2.1, 2.1)
    ax.set_xlabel("Eingabemerkmal x")
    ax.set_ylabel("Zielwert y")
    ax.set_title(f"{label} | Train-R² = {r2_tr:.2f} vs. Wahres Test-R² = {r2_te:.2f}")
    ax.legend(loc="lower left")
    plt.tight_layout()

    summary = mo.md(
        f"""
        | Kennzahl | Wert | Einordnung |
        |---|---:|---|
        | **Train-$R^2$** (80 Punkte mit Rauschen) | {r2_tr:.3f} | Wie eng schmiegt sich die Kurve an die Trainingspunkte? |
        | **Wahres Test-$R^2$** (auf $\\sin(x)$) | {r2_te:.3f} | Wie gut trifft das Modell den wahren Zusammenhang? |
        | **Test-RMSE** | {rmse_te:.3f} | Mittlerer Vorhersagefehler in Einheiten von $y$ |
        """
    )
    mo.vstack([fig, summary])
    return


if __name__ == "__main__":
    app.run()
