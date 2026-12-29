import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    from pathlib import Path
    import marimo as mo
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.model_selection import train_test_split
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.metrics import accuracy_score

    return (
        DecisionTreeClassifier,
        GradientBoostingClassifier,
        Path,
        RandomForestClassifier,
        accuracy_score,
        mo,
        pd,
        plt,
        train_test_split,
    )


@app.cell
def _(mo):
    mo.md(
        """
        # Lecture 05 - Lab 2: Tree Depth & Ensemble Effect on 4,412 Patients

        Explore on the full hospital dataset (`datasets/krankenhaus.csv`, 4,412 records,
        70/30 split with `stratify=y`) how a single deep decision tree tips into overfitting
        (**Mode A**) and how Random Forest and Gradient Boosting generalize steadily starting
        from a single tree (B = 1) by combining many trees (**Mode B**).
        """
    )
    return


@app.cell
def _(mo):
    mode_select = mo.ui.dropdown(
        options={
            "A. Tree depth max_depth (1 to 20)": "depth",
            "B. Number of trees B in ensemble (1 to 200)": "ntrees",
        },
        value="A. Tree depth max_depth (1 to 20)",
        label="Experiment on 4,412 Patients",
    )
    depth_slider = mo.ui.slider(start=1, stop=20, step=1, value=5, label="Selected tree depth max_depth")
    ntrees_slider = mo.ui.slider(
        start=1, stop=200, step=1, value=50, label="Number of trees B (from single tree B = 1)"
    )
    mo.hstack([mode_select, depth_slider, ntrees_slider])
    return depth_slider, mode_select, ntrees_slider


@app.cell
def _(
    DecisionTreeClassifier,
    GradientBoostingClassifier,
    Path,
    RandomForestClassifier,
    accuracy_score,
    pd,
    train_test_split,
):
    csv_candidates = [
        Path("datasets/krankenhaus.csv"),
        Path("../../datasets/krankenhaus.csv"),
        Path("../../../datasets/krankenhaus.csv"),
    ]
    csv_found = next((p for p in csv_candidates if p.exists()), None)

    depths = list(range(1, 21))
    n_grid = [1, 2, 3, 5, 8, 12, 20, 35, 50, 75, 100, 150, 200]

    if csv_found is not None:
        df = pd.read_csv(csv_found)
        df["SEX"] = df["SEX"].map({"F": 1, "M": 0})
        y = df["SOURCE"].map({"in": 1, "out": 0})
        X = df.drop(columns=["SOURCE"])
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)

        dt_tr = [accuracy_score(y_tr, DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_tr, y_tr).predict(X_tr)) * 100 for d in depths]
        dt_te = [accuracy_score(y_te, DecisionTreeClassifier(max_depth=d, random_state=42).fit(X_tr, y_tr).predict(X_te)) * 100 for d in depths]
        rf_d_te = [accuracy_score(y_te, RandomForestClassifier(n_estimators=100, max_depth=d, random_state=42).fit(X_tr, y_tr).predict(X_te)) * 100 for d in depths]
        rf_n_te = [accuracy_score(y_te, RandomForestClassifier(n_estimators=n, random_state=42).fit(X_tr, y_tr).predict(X_te)) * 100 for n in n_grid]
        gb_n_te = [accuracy_score(y_te, GradientBoostingClassifier(n_estimators=n, max_depth=3, learning_rate=0.05, random_state=42).fit(X_tr, y_tr).predict(X_te)) * 100 for n in n_grid]
        data_ok = True
    else:
        dt_tr = dt_te = rf_d_te = rf_n_te = gb_n_te = []
        data_ok = False
    return data_ok, depths, dt_te, dt_tr, gb_n_te, n_grid, rf_d_te, rf_n_te


@app.cell
def _(
    data_ok,
    depth_slider,
    depths,
    dt_te,
    dt_tr,
    gb_n_te,
    mo,
    mode_select,
    n_grid,
    ntrees_slider,
    plt,
    rf_d_te,
    rf_n_te,
):
    if not data_ok:
        view = mo.md("*Note: Provide `datasets/krankenhaus.csv` to compute the curves live.*")
    elif mode_select.value == "depth":
        d_cur = int(depth_slider.value)
        idx = d_cur - 1
        fig, ax = plt.subplots(figsize=(8.6, 4.1))
        ax.axhline(59.6, ls=":", color="#7c8288", lw=1.4, label="Majority Baseline (59.6%)")
        ax.plot(depths, dt_tr, "o-", color="#c0483a", lw=2.2, label="Single Tree Train")
        ax.plot(depths, dt_te, "s-", color="#2c5f76", lw=2.3, label="Single Tree Test")
        ax.plot(depths, rf_d_te, "^--", color="#2c7a6b", lw=2.2, label="Random Forest Test (100 trees)")
        ax.axvline(d_cur, ls=":", color="#b8732a", lw=1.6)
        ax.set_xlabel("Maximum tree depth max_depth")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(56, 103)
        ax.set_title(
            f"Depth {d_cur}: Single Tree Train {dt_tr[idx]:.1f}% | Test {dt_te[idx]:.1f}% | Random Forest Test {rf_d_te[idx]:.1f}%"
        )
        ax.legend(loc="center right", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        tbl = mo.md(
            f"""
            | Metric at Depth {d_cur} | Value |
            |---|---:|
            | **Single Tree Train** | {dt_tr[idx]:.1f}% |
            | **Single Tree Test** | {dt_te[idx]:.1f}% |
            | **Random Forest Test (100 trees)** | {rf_d_te[idx]:.1f}% |
            | **Majority Baseline** | 59.6% |
            """
        )
        view = mo.vstack([fig, tbl])
    else:
        b_cur = int(ntrees_slider.value)
        idx = min(range(len(n_grid)), key=lambda i: abs(n_grid[i] - b_cur))
        b_near = n_grid[idx]
        fig, ax = plt.subplots(figsize=(8.6, 4.1))
        ax.axhline(59.6, ls=":", color="#7c8288", lw=1.4, label="Majority Baseline (59.6%)")
        ax.plot(n_grid, rf_n_te, "o-", color="#2c7a6b", lw=2.3, label="Random Forest Test")
        ax.plot(n_grid, gb_n_te, "s--", color="#2c5f76", lw=2.2, label="Gradient Boosting Test (depth 3, lr=0.05)")
        ax.axvline(b_near, ls=":", color="#b8732a", lw=1.6)
        ax.set_xlabel("Number of trees B in ensemble (from single tree B = 1)")
        ax.set_ylabel("Test Accuracy (%)")
        ax.set_ylim(56, 80)
        ax.set_title(
            f"B = {b_near} trees: Random Forest {rf_n_te[idx]:.1f}% (+{rf_n_te[idx] - rf_n_te[0]:.1f} pp vs. B = 1) | Gradient Boosting {gb_n_te[idx]:.1f}%"
        )
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        tbl = mo.md(
            f"""
            | Metric at B = {b_near} Trees | Value |
            |---|---:|
            | **Random Forest Test** | {rf_n_te[idx]:.1f}% |
            | **Gradient Boosting Test** | {gb_n_te[idx]:.1f}% |
            | **RF gain vs. 1 tree (B = 1)** | +{rf_n_te[idx] - rf_n_te[0]:.1f} percentage points |
            | **Majority Baseline** | 59.6% |
            """
        )
        view = mo.vstack([fig, tbl])
    view
    return


if __name__ == "__main__":
    app.run()
