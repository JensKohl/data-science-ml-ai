import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import marimo as mo
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.datasets import make_moons
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.metrics import accuracy_score, log_loss

    return (
        CalibratedClassifierCV,
        DecisionTreeClassifier,
        GaussianNB,
        HistGradientBoostingClassifier,
        KNeighborsClassifier,
        LogisticRegression,
        Path,
        RandomForestClassifier,
        SVC,
        StandardScaler,
        accuracy_score,
        log_loss,
        make_moons,
        make_pipeline,
        mo,
        np,
        pd,
        plt,
        train_test_split,
    )


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 05 – Labor 1: Entscheidungsgrenzen von sieben Klassifikatoren

        Vergleichen Sie alle **sieben Klassifikationsverfahren** auf zwei Datensätzen:
        den nicht-linearen **verrauschten Halbmonden** sowie einem echten **2D-Ausschnitt des Krankenhaus-Datensatzes**
        (*Thrombozyten vs. Leukozyten*, n = 195). Steuern Sie den jeweils passenden Hyperparameter
        (inkl. Einzelbaum-Baseline B = 1 bzw. M = 1 bei den Ensembles) und beobachten Sie Trennlinie,
        Train-/Test-Genauigkeit und Log-Loss.
        """
    )
    return


@app.cell
def _(mo):
    dataset_select = mo.ui.dropdown(
        options={
            "1. Verrauschte Halbmonde (2D)": "moons",
            "2. Krankenhaus 2D (Thrombozyten/Leuko.)": "hospital",
        },
        value="1. Verrauschte Halbmonde (2D)",
        label="Datensatz",
    )
    clf_select = mo.ui.dropdown(
        options={
            "1. Logistische Regression (Gerade)": "logreg",
            "2. Gaussian Naive Bayes": "gnb",
            "3. k-NN-Klassifikator": "knn",
            "4. SVM (RBF-Kernel)": "svm",
            "5. Entscheidungsbaum (CART)": "tree",
            "6. Random Forest (Bagging)": "rf",
            "7. HistGradientBoosting (Boosting)": "gb",
        },
        value="5. Entscheidungsbaum (CART)",
        label="Klassifikationsverfahren",
    )
    mo.hstack([dataset_select, clf_select])
    return clf_select, dataset_select


@app.cell
def _(clf_select, mo):
    kind = clf_select.value
    if kind == "logreg":
        param_ctrl = mo.ui.slider(start=0.2, stop=5.0, step=0.2, value=1.4, label="Regularisierung C (Invers)")
    elif kind == "knn":
        param_ctrl = mo.ui.slider(start=1, stop=25, step=2, value=7, label="Anzahl Nachbarn k")
    elif kind == "svm":
        param_ctrl = mo.ui.slider(start=0.2, stop=4.0, step=0.2, value=1.2, label="Kernel-Schärfe gamma (RBF)")
    elif kind == "tree":
        param_ctrl = mo.ui.slider(start=1, stop=14, step=1, value=4, label="Maximale Baumtiefe max_depth")
    elif kind == "rf":
        param_ctrl = mo.ui.slider(start=1, stop=50, step=1, value=25, label="Anzahl Bäume im Wald B")
    elif kind == "gb":
        param_ctrl = mo.ui.slider(start=1, stop=50, step=1, value=18, label="Anzahl Boosting-Schritte M")
    else:
        param_ctrl = None

    if param_ctrl is not None:
        param_ctrl
    else:
        mo.md("*Gaussian Naive Bayes benötigt keinen Hyperparameter-Slider.*")
    return (param_ctrl,)


@app.cell
def _(
    CalibratedClassifierCV,
    DecisionTreeClassifier,
    GaussianNB,
    HistGradientBoostingClassifier,
    KNeighborsClassifier,
    LogisticRegression,
    Path,
    RandomForestClassifier,
    SVC,
    StandardScaler,
    accuracy_score,
    clf_select,
    dataset_select,
    log_loss,
    make_moons,
    make_pipeline,
    mo,
    np,
    param_ctrl,
    pd,
    plt,
    train_test_split,
):
    if dataset_select.value == "hospital":
        csv_candidates = [
            Path("datasets/krankenhaus.csv"),
            Path("../../datasets/krankenhaus.csv"),
        ]
        csv_found = next((p for p in csv_candidates if p.exists()), None)
        if csv_found is not None:
            df_h = pd.read_csv(csv_found)
            df_h = df_h[(df_h["THROMBOCYTE"] <= 600) & (df_h["LEUCOCYTE"] <= 26)]
            df_h, _ = train_test_split(
                df_h, train_size=195, stratify=df_h["SOURCE"], random_state=42
            )
            X = df_h[["THROMBOCYTE", "LEUCOCYTE"]].to_numpy(dtype=float)
            y = (df_h["SOURCE"] == "in").astype(int).to_numpy()
        else:
            rng_fb = np.random.default_rng(42)
            throm = rng_fb.normal(245, 95, 195).clip(35, 580)
            leuc = rng_fb.normal(8.8, 4.2, 195).clip(1.8, 25.0)
            X = np.column_stack([throm, leuc])
            risk = ((throm < 145) | (throm > 390) | (leuc > 12.5)).astype(float)
            y = (rng_fb.random(195) < (0.20 + 0.58 * risk)).astype(int)
        x_lbl, y_lbl = "Thrombozyten (Tsd./µl)", "Leukozyten (Tsd./µl)"
        c0_lbl, c1_lbl = "Ambulant (0)", "Stationär (1)"
    else:
        X, y = make_moons(n_samples=300, noise=0.26, random_state=42)
        x_lbl, y_lbl = "Merkmal x₁", "Merkmal x₂"
        c0_lbl, c1_lbl = "Klasse 0 (Train)", "Klasse 1 (Train)"

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.35, random_state=42, stratify=y
    )

    kind = clf_select.value
    pval = param_ctrl.value if param_ctrl is not None else None
    if kind == "logreg":
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=float(pval)))
        label = f"Logistische Regression (C={pval:.1f})"
    elif kind == "gnb":
        mdl = GaussianNB()
        label = "Gaussian Naive Bayes"
    elif kind == "knn":
        mdl = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=int(pval)))
        label = f"k-NN (k={int(pval)})"
    elif kind == "svm":
        mdl = make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(SVC(kernel="rbf", C=2.0, gamma=float(pval), random_state=42)),
        )
        label = f"SVM (RBF, gamma={pval:.1f})"
    elif kind == "tree":
        mdl = DecisionTreeClassifier(max_depth=int(pval), random_state=42)
        label = f"Entscheidungsbaum (max_depth={int(pval)})"
    elif kind == "rf":
        mdl = RandomForestClassifier(n_estimators=int(pval), max_depth=6, random_state=42)
        label = f"Random Forest (B={int(pval)} Bäume)"
    else:
        mdl = HistGradientBoostingClassifier(
            max_iter=int(pval),
            max_depth=3,
            learning_rate=0.10,
            random_state=42,
        )
        label = f"HistGradientBoosting (M={int(pval)} Schritte)"

    mdl.fit(X_tr, y_tr)
    acc_tr = float(accuracy_score(y_tr, mdl.predict(X_tr))) * 100
    acc_te = float(accuracy_score(y_te, mdl.predict(X_te))) * 100
    ll_te = float(log_loss(y_te, mdl.predict_proba(X_te)))

    pad_x = (X[:, 0].max() - X[:, 0].min()) * 0.08
    pad_y = (X[:, 1].max() - X[:, 1].min()) * 0.08
    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - pad_x, X[:, 0].max() + pad_x, 180),
        np.linspace(X[:, 1].min() - pad_y, X[:, 1].max() + pad_y, 180),
    )
    zz = mdl.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.contourf(xx, yy, zz, levels=np.linspace(0, 1, 21), cmap="RdYlBu_r", alpha=0.30)
    ax.contour(xx, yy, zz, levels=[0.5], colors=["#1e293b"], linewidths=2.0)
    ax.scatter(X_tr[y_tr == 0, 0], X_tr[y_tr == 0, 1], s=30, color="#2c5f76", label=c0_lbl)
    ax.scatter(X_tr[y_tr == 1, 0], X_tr[y_tr == 1, 1], s=30, color="#b8732a", label=c1_lbl)
    ax.scatter(
        X_te[y_te == 0, 0], X_te[y_te == 0, 1], s=24, facecolors="none", edgecolors="#2c5f76", linewidths=1.3
    )
    ax.scatter(
        X_te[y_te == 1, 0], X_te[y_te == 1, 1], s=24, facecolors="none", edgecolors="#b8732a", linewidths=1.3,
        label="Testpunkte (○)"
    )
    ax.set_xlabel(x_lbl)
    ax.set_ylabel(y_lbl)
    ax.set_title(f"{label} | Train-Acc: {acc_tr:.1f} % | Test-Acc: {acc_te:.1f} %")
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()

    gap = acc_tr - acc_te
    diag = "Overfitting!" if gap > 11 else ("Underfitting" if dataset_select.value == "moons" and acc_te < 85 else "Gute Balance")
    tbl = mo.md(
        f"""
        | Kennzahl | Wert | Bedeutung |
        |---|---|---|
        | **Trainings-Genauigkeit** | {acc_tr:.1f} % | Trefferquote auf den bekannten Trainingspunkten |
        | **Test-Genauigkeit** | {acc_te:.1f} % | Generalisierung auf ungesehenen Testpunkten |
        | **Test-Log-Loss (Kreuzentropie)** | {ll_te:.3f} | Qualität der geschätzten Wahrscheinlichkeiten (kleiner = besser) |
        | **Diagnose** | **{diag}** | Abstand Train vs. Test: {gap:+.1f} Prozentpunkte |
        """
    )
    mo.vstack([fig, tbl])
    return


if __name__ == "__main__":
    app.run()
