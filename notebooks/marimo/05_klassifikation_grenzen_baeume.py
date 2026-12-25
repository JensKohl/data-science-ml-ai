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
        # Vorlesung 05: Entscheidungsgrenzen, Entscheidungsbäume & Ensembles

        Vergleichen Sie im ersten Abschnitt **sieben Klassifikationsverfahren** auf zwei Datensätzen:
        den nicht-linearen **Halbmonden** sowie einem echten **2D-Ausschnitt des Krankenhaus-Datensatzes**
        (*Thrombozyten vs. Leukozyten*). Beobachten Sie im zweiten Abschnitt, wie ein einzelner tiefer
        Entscheidungsbaum auf den Trainingsdaten `100 %` erreicht und auf den Testdaten einbricht,
        während **Random Forest (Bagging)** und **Gradient Boosting** stabil generalisieren.
        """
    )
    return


@app.cell
def _(mo):
    dataset_select = mo.ui.dropdown(
        options={
            "1. Verrauschte Halbmonde (Nichtlinearität)": "moons",
            "2. Krankenhaus 2D (Thrombozyten vs. Leukozyten)": "hospital",
        },
        value="1. Verrauschte Halbmonde (Nichtlinearität)",
        label="Datensatz",
    )
    clf_select = mo.ui.dropdown(
        options={
            "1. Logistische Regression": "logreg",
            "2. Gaussian Naive Bayes": "gnb",
            "3. k-NN-Klassifikator": "knn",
            "4. SVM (RBF-Kernel)": "svm",
            "5. Entscheidungsbaum (CART)": "tree",
            "6. Random Forest (Bagging)": "rf",
            "7. HistGradientBoosting (Boosting)": "gb",
        },
        value="5. Entscheidungsbaum (CART)",
        label="Klassifikator",
    )
    depth_slider = mo.ui.slider(start=1, stop=14, step=1, value=4, label="Baumtiefe max_depth")
    k_slider = mo.ui.slider(start=1, stop=25, step=2, value=7, label="Nachbarn k (k-NN)")
    trees_slider = mo.ui.slider(start=5, stop=150, step=5, value=50, label="Anzahl Bäume (Ensemble)")
    svm_gamma = mo.ui.slider(start=0.2, stop=4.0, step=0.2, value=1.2, label="SVM-Schärfe gamma")

    mo.vstack(
        [
            mo.hstack([dataset_select, clf_select]),
            mo.hstack([depth_slider, trees_slider, k_slider, svm_gamma]),
        ]
    )
    return clf_select, dataset_select, depth_slider, k_slider, svm_gamma, trees_slider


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
    depth_slider,
    k_slider,
    log_loss,
    make_moons,
    make_pipeline,
    mo,
    np,
    pd,
    plt,
    svm_gamma,
    train_test_split,
    trees_slider,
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
            throm = rng_fb.normal(245, 95, 300).clip(35, 580)
            leuc = rng_fb.normal(8.8, 4.2, 300).clip(1.8, 25.0)
            X = np.column_stack([throm, leuc])
            risk = ((throm < 145) | (throm > 390) | (leuc > 12.5)).astype(float)
            y = (rng_fb.random(300) < (0.20 + 0.58 * risk)).astype(int)
        x_lbl, y_lbl = "Thrombozyten (Tsd./µl)", "Leukozyten (Tsd./µl)"
    else:
        X, y = make_moons(n_samples=300, noise=0.26, random_state=42)
        x_lbl, y_lbl = "Merkmal x₁", "Merkmal x₂"

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.35, random_state=42, stratify=y
    )

    kind = clf_select.value
    if kind == "logreg":
        mdl = make_pipeline(StandardScaler(), LogisticRegression())
        label = "Logistische Regression"
    elif kind == "gnb":
        mdl = GaussianNB()
        label = "Gaussian Naive Bayes"
    elif kind == "knn":
        mdl = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k_slider.value))
        label = f"k-NN (k={k_slider.value})"
    elif kind == "svm":
        mdl = make_pipeline(
            StandardScaler(),
            CalibratedClassifierCV(SVC(kernel="rbf", C=2.0, gamma=svm_gamma.value, random_state=42)),
        )
        label = f"SVM (RBF, gamma={svm_gamma.value:.1f})"
    elif kind == "tree":
        mdl = DecisionTreeClassifier(max_depth=depth_slider.value, random_state=42)
        label = f"Entscheidungsbaum (max_depth={depth_slider.value})"
    elif kind == "rf":
        mdl = RandomForestClassifier(
            n_estimators=trees_slider.value, max_depth=depth_slider.value, random_state=42
        )
        label = f"Random Forest ({trees_slider.value} Bäume, Tiefe {depth_slider.value})"
    else:
        mdl = HistGradientBoostingClassifier(
            max_iter=trees_slider.value,
            max_depth=depth_slider.value,
            learning_rate=0.08,
            random_state=42,
        )
        label = f"HistGradientBoosting ({trees_slider.value} Schritte, Tiefe {depth_slider.value})"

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

    fig, ax = plt.subplots(figsize=(8.4, 4.1))
    ax.contourf(xx, yy, zz, levels=np.linspace(0, 1, 21), cmap="RdYlBu_r", alpha=0.30)
    ax.contour(xx, yy, zz, levels=[0.5], colors=["#1e293b"], linewidths=2.0)
    ax.scatter(
        X_tr[y_tr == 0, 0], X_tr[y_tr == 0, 1], s=30, color="#2c5f76", label="Klasse 0 (Train)"
    )
    ax.scatter(
        X_tr[y_tr == 1, 0], X_tr[y_tr == 1, 1], s=30, color="#b8732a", label="Klasse 1 (Train)"
    )
    ax.set_xlabel(x_lbl)
    ax.set_ylabel(y_lbl)
    ax.set_title(f"{label} | Train-Acc: {acc_tr:.1f} % | Test-Acc: {acc_te:.1f} %")
    ax.legend(loc="upper right")
    plt.tight_layout()

    tbl = mo.md(
        f"""
        | Kennzahl | Wert | Bedeutung |
        |---|---|---|
        | **Trainings-Genauigkeit** | `{acc_tr:.1f} %` | Trefferquote auf den bekannten Trainingspunkten |
        | **Test-Genauigkeit** | `{acc_te:.1f} %` | Echte Generalisierung auf ungesehenen Testpunkten |
        | **Test-Log-Loss (Kreuzentropie)** | `{ll_te:.3f}` | Qualität der geschätzten Wahrscheinlichkeiten (kleiner = besser) |
        """
    )
    mo.vstack([fig, tbl])
    return


@app.cell
def _(mo):
    max_d_slider = mo.ui.slider(
        start=1, stop=18, step=1, value=5, label="Maximale Tiefe (Krankenhaus-Vergleich)"
    )
    n_est_slider = mo.ui.slider(
        start=10, stop=200, step=10, value=100, label="Anzahl Bäume im Random Forest"
    )
    mo.vstack(
        [
            mo.md("## Abschnitt 2: Baumtiefe vs. Random-Forest-Stabilität auf 4.412 Patienten"),
            mo.hstack([max_d_slider, n_est_slider]),
        ]
    )
    return max_d_slider, n_est_slider


@app.cell
def _(
    CalibratedClassifierCV,
    DecisionTreeClassifier,
    HistGradientBoostingClassifier,
    Path,
    RandomForestClassifier,
    accuracy_score,
    max_d_slider,
    mo,
    n_est_slider,
    pd,
    plt,
    train_test_split,
):
    csv_candidates = [Path("datasets/krankenhaus.csv"), Path("../../datasets/krankenhaus.csv")]
    csv_found = next((p for p in csv_candidates if p.exists()), None)
    if csv_found is not None:
        df_all = pd.read_csv(csv_found)
        df_all["SEX"] = df_all["SEX"].map({"F": 1, "M": 0})
        y_all = df_all["SOURCE"].map({"in": 1, "out": 0})
        X_all = df_all.drop(columns=["SOURCE"])
        X_tr2, X_te2, y_tr2, y_te2 = train_test_split(
            X_all, y_all, test_size=0.30, random_state=42, stratify=y_all
        )

        depths = list(range(1, 19))
        dt_tr_curve, dt_te_curve = [], []
        for d in depths:
            dt = DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_tr2, y_tr2)
            dt_tr_curve.append(accuracy_score(y_tr2, dt.predict(X_tr2)) * 100)
            dt_te_curve.append(accuracy_score(y_te2, dt.predict(X_te2)) * 100)

        rf2 = RandomForestClassifier(
            n_estimators=n_est_slider.value, max_depth=max_d_slider.value, random_state=42
        ).fit(X_tr2, y_tr2)
        hgb2 = HistGradientBoostingClassifier(
            max_iter=n_est_slider.value,
            max_depth=max_d_slider.value,
            learning_rate=0.05,
            random_state=42,
        ).fit(X_tr2, y_tr2)
        rf_acc = accuracy_score(y_te2, rf2.predict(X_te2)) * 100
        hgb_acc = accuracy_score(y_te2, hgb2.predict(X_te2)) * 100

        fig2, ax2 = plt.subplots(figsize=(8.4, 3.8))
        ax2.plot(depths, dt_tr_curve, "o-", color="#c0483a", label="Einzelbaum Train-Acc")
        ax2.plot(depths, dt_te_curve, "s-", color="#2c5f76", label="Einzelbaum Test-Acc")
        ax2.axhline(rf_acc, ls="--", color="#2c7a6b", lw=2.2, label=f"Random Forest Test ({rf_acc:.1f} %)")
        ax2.axvline(max_d_slider.value, ls=":", color="#b8732a")
        ax2.set_xlabel("Maximale Baumtiefe max_depth")
        ax2.set_ylabel("Genauigkeit (%)")
        ax2.set_title(
            f"Tiefe {max_d_slider.value}: Einzelbaum Test {dt_te_curve[max_d_slider.value - 1]:.1f} % | RF {rf_acc:.1f} % | HistGB {hgb_acc:.1f} %"
        )
        ax2.legend(loc="center right")
        plt.tight_layout()
        out_view = mo.vstack([fig2])
    else:
        out_view = mo.md("*Hinweis: Legen Sie `datasets/krankenhaus.csv` bereit, um die 4.412-Patienten-Kurve live zu berechnen.*")
    out_view
    return


if __name__ == "__main__":
    app.run()
