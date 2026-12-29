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
        # Lecture 05 - Lab 1: Decision Boundaries of Seven Classifiers

        Compare all **seven classification algorithms** on two datasets:
        the non-linear **noisy half-moons** and a real **2D slice of the hospital dataset**
        (*platelets vs. leukocytes*, n = 195). Adjust each algorithm's key hyperparameter
        (including the single-tree baseline B = 1 or M = 1 for ensembles) and inspect
        the decision boundary, Train/Test accuracy, and Log Loss.
        """
    )
    return


@app.cell
def _(mo):
    dataset_select = mo.ui.dropdown(
        options={
            "1. Noisy Half-Moons (2D)": "moons",
            "2. Hospital 2D (Platelets / Leukocytes)": "hospital",
        },
        value="1. Noisy Half-Moons (2D)",
        label="Dataset",
    )
    clf_select = mo.ui.dropdown(
        options={
            "1. Logistic Regression (Line)": "logreg",
            "2. Gaussian Naive Bayes": "gnb",
            "3. k-NN Classifier": "knn",
            "4. SVM (RBF Kernel)": "svm",
            "5. Decision Tree (CART)": "tree",
            "6. Random Forest (Bagging)": "rf",
            "7. HistGradientBoosting (Boosting)": "gb",
        },
        value="5. Decision Tree (CART)",
        label="Classification Algorithm",
    )
    mo.hstack([dataset_select, clf_select])
    return clf_select, dataset_select


@app.cell
def _(clf_select, mo):
    kind = clf_select.value
    if kind == "logreg":
        param_ctrl = mo.ui.slider(start=0.2, stop=5.0, step=0.2, value=1.4, label="Regularization C (inverse)")
    elif kind == "knn":
        param_ctrl = mo.ui.slider(start=1, stop=25, step=2, value=7, label="Number of neighbors k")
    elif kind == "svm":
        param_ctrl = mo.ui.slider(start=0.2, stop=4.0, step=0.2, value=1.2, label="Kernel sharpness gamma (RBF)")
    elif kind == "tree":
        param_ctrl = mo.ui.slider(start=1, stop=14, step=1, value=4, label="Maximum tree depth max_depth")
    elif kind == "rf":
        param_ctrl = mo.ui.slider(start=1, stop=50, step=1, value=25, label="Number of trees in forest B")
    elif kind == "gb":
        param_ctrl = mo.ui.slider(start=1, stop=50, step=1, value=18, label="Number of boosting steps M")
    else:
        param_ctrl = None

    if param_ctrl is not None:
        param_ctrl
    else:
        mo.md("*Gaussian Naive Bayes does not require a hyperparameter slider.*")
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
            Path("../../../datasets/krankenhaus.csv"),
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
        x_lbl, y_lbl = "Platelets (thousand/µl)", "Leukocytes (thousand/µl)"
        c0_lbl, c1_lbl = "Outpatient (0)", "Inpatient (1)"
    else:
        X, y = make_moons(n_samples=300, noise=0.26, random_state=42)
        x_lbl, y_lbl = "Feature x₁", "Feature x₂"
        c0_lbl, c1_lbl = "Class 0 (Train)", "Class 1 (Train)"

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.35, random_state=42, stratify=y
    )

    kind = clf_select.value
    pval = param_ctrl.value if param_ctrl is not None else None
    if kind == "logreg":
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=float(pval)))
        label = f"Logistic Regression (C={pval:.1f})"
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
        label = f"Decision Tree (max_depth={int(pval)})"
    elif kind == "rf":
        mdl = RandomForestClassifier(n_estimators=int(pval), max_depth=6, random_state=42)
        label = f"Random Forest (B={int(pval)} trees)"
    else:
        mdl = HistGradientBoostingClassifier(
            max_iter=int(pval),
            max_depth=3,
            learning_rate=0.10,
            random_state=42,
        )
        label = f"HistGradientBoosting (M={int(pval)} steps)"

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
        label="Test points (○)"
    )
    ax.set_xlabel(x_lbl)
    ax.set_ylabel(y_lbl)
    ax.set_title(f"{label} | Train Acc: {acc_tr:.1f}% | Test Acc: {acc_te:.1f}%")
    ax.legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()

    gap = acc_tr - acc_te
    diag = "Overfitting!" if gap > 11 else ("Underfitting" if dataset_select.value == "moons" and acc_te < 85 else "Good balance")
    tbl = mo.md(
        f"""
        | Metric | Value | Meaning |
        |---|---|---|
        | **Training Accuracy** | {acc_tr:.1f}% | Hit rate on the known training points |
        | **Test Accuracy** | {acc_te:.1f}% | Generalization on unseen test points |
        | **Test Log Loss (Cross-Entropy)** | {ll_te:.3f} | Quality of predicted probabilities (lower = better) |
        | **Diagnosis** | **{diag}** | Train vs. Test gap: {gap:+.1f} percentage points |
        """
    )
    mo.vstack([fig, tbl])
    return


if __name__ == "__main__":
    app.run()
