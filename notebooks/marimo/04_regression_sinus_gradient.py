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
        # Vorlesung 04: Regression an der verrauschten Sinuskurve & Gradient Descent

        Erproben Sie im ersten Abschnitt, wie unterschiedliche Regressionsverfahren dieselben
        **80 verrauschten Trainingspunkte** einer Sinuskurve annähern und warum ein hohes
        **Train-$R^2$** auf den Trainingspunkten noch keine gute Generalisierung auf der wahren
        Kurve $\\sin(x)$ beweist. Im zweiten Abschnitt steuern Sie die **Lernrate $\\eta$** im
        Gradientenabstieg.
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
    alpha_slider = mo.ui.slider(
        start=0.0, stop=5.0, step=0.1, value=0.1, label="Ridge-Stärke alpha"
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
    svr_c_slider = mo.ui.slider(
        start=0.5, stop=20.0, step=0.5, value=2.0, label="SVR-Strafe C"
    )
    svr_eps_slider = mo.ui.slider(
        start=0.05, stop=0.35, step=0.05, value=0.10, label="SVR-Schlauchbreite epsilon"
    )
    mo.vstack(
        [
            mo.hstack([model_select, degree_slider, alpha_slider]),
            mo.hstack([k_slider, weight_select, depth_slider]),
            mo.hstack([svr_c_slider, svr_eps_slider]),
        ]
    )
    return (
        alpha_slider,
        degree_slider,
        depth_slider,
        k_slider,
        model_select,
        svr_c_slider,
        svr_eps_slider,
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
    alpha_slider,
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
    svr_c_slider,
    svr_eps_slider,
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
        d = degree_slider.value
        a = alpha_slider.value
        reg = LinearRegression() if a == 0 else Ridge(alpha=a)
        mdl = make_pipeline(StandardScaler(), PolynomialFeatures(d), reg)
        label = f"Polynom Grad {d} (alpha={a:.1f})"
    elif kind == "knn":
        mdl = KNeighborsRegressor(
            n_neighbors=k_slider.value, weights=weight_select.value
        )
        label = f"k-NN (k={k_slider.value}, {weight_select.value})"
    elif kind == "svr":
        c_val = svr_c_slider.value
        eps_val = svr_eps_slider.value
        mdl = make_pipeline(
            StandardScaler(), SVR(kernel="rbf", C=c_val, epsilon=eps_val)
        )
        label = f"SVR (RBF-Kernel, C={c_val:.1f}, eps={eps_val:.2f})"
    else:
        mdl = DecisionTreeRegressor(max_depth=depth_slider.value, random_state=0)
        label = f"Entscheidungsbaum (max_depth={depth_slider.value})"

    mdl.fit(X_train, y_train)
    pred_train = mdl.predict(X_train)
    pred_grid = mdl.predict(X_grid)

    r2_tr = float(r2_score(y_train, pred_train))
    r2_te = float(r2_score(y_true, pred_grid))
    rmse_te = float(np.sqrt(mean_squared_error(y_true, pred_grid)))

    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    ax.plot(X_grid.ravel(), y_true, ":", color="#64748b", lw=2.0, label="Wahre Funktion sin(x)")
    ax.scatter(X_train.ravel(), y_train, s=26, color="#2c5f76", alpha=0.8, label="80 Trainingspunkte (mit Rauschen)")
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
        |---|---|---|
        | **Train-$R^2$** (80 Punkte mit Rauschen) | `{r2_tr:.3f}` | Wie eng schmiegt sich die Kurve an die Trainingspunkte? |
        | **Wahres Test-$R^2$** (auf $\\sin(x)$) | `{r2_te:.3f}` | Wie gut trifft das Modell den wahren Zusammenhang? |
        | **Test-RMSE** | `{rmse_te:.3f}` | Mittlerer Vorhersagefehler in Einheiten von $y$ |
        """
    )
    mo.vstack([fig, summary])
    return


@app.cell
def _(mo):
    lr_slider = mo.ui.slider(
        start=0.02, stop=1.06, step=0.04, value=0.26, label="Lernrate eta (Gradient Descent)"
    )
    steps_slider = mo.ui.slider(
        start=1, stop=30, step=1, value=12, label="Anzahl Update-Schritte"
    )
    outlier_box = mo.ui.checkbox(
        value=False, label="Ausreißer hinzufügen (Luxus-Penthouse: 98 m², 3.450 €)"
    )
    mo.hstack([lr_slider, steps_slider, outlier_box])
    return lr_slider, outlier_box, steps_slider


@app.cell
def _(lr_slider, mo, np, outlier_box, plt, steps_slider):
    rng_rent = np.random.default_rng(7)
    sqm = np.array([28, 36, 44, 52, 60, 68, 76, 85, 94, 105], dtype=float)
    rent = 220 + 13.5 * sqm + rng_rent.normal(0, 75, size=len(sqm))
    if outlier_box.value:
        sqm = np.append(sqm, 98.0)
        rent = np.append(rent, 3450.0)

    z = (sqm - sqm.mean()) / sqm.std()
    b_opt = float(rent.mean())
    w_opt = float(np.mean(z * (rent - b_opt)))

    w = -250.0
    eta = lr_slider.value
    history = [w]
    for _ in range(steps_slider.value):
        grad = -2.0 * float(np.mean(z * (rent - (b_opt + w * z))))
        # Normierte Schrittweite, so daß eta = 1.0 exakt die Stabilitätsgrenze markiert
        w = w - eta * 0.5 * grad
        history.append(w)

    ws = np.linspace(w_opt - 650, w_opt + 650, 200)
    losses = [float(np.mean((rent - (b_opt + wi * z)) ** 2)) for wi in ws]
    hist_losses = [float(np.mean((rent - (b_opt + wi * z)) ** 2)) for wi in history]

    fig2, axes2 = plt.subplots(1, 2, figsize=(9.4, 3.8))
    xg = np.linspace(22, 112, 100)
    zg = (xg - sqm.mean()) / sqm.std()
    axes2[0].scatter(sqm, rent, color="#2c5f76", s=36, label="Wohnungen")
    axes2[0].plot(xg, b_opt + w_opt * zg, "--", color="#64748b", label="Optimum (MSE)")
    axes2[0].plot(xg, b_opt + history[-1] * zg, color="#2c7a6b", lw=2.4, label=f"Schritt {steps_slider.value}")
    axes2[0].set_title("Aktuelle Regressionsgerade")
    axes2[0].set_xlabel("Wohnfläche (m²)")
    axes2[0].set_ylabel("Kaltmiete (€)")
    axes2[0].legend()

    axes2[1].plot(ws, losses, color="#2c5f76", lw=2.0, label="Verlustparabel MSE(w)")
    axes2[1].plot(history, hist_losses, "o-", color="#b8732a", markersize=5, label="Gradient-Pfad")
    axes2[1].set_title(f"Gradient Descent (eta = {eta:.2f})")
    axes2[1].set_xlabel("Steigungsgewicht w (standardisiert)")
    axes2[1].set_ylabel("MSE")
    axes2[1].legend()
    plt.tight_layout()
    mo.vstack([fig2])
    return


if __name__ == "__main__":
    app.run()
