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
        # Vorlesung 05 – Labor 2: Baumtiefe & Ensemble-Effekt auf 4.412 Patienten

        Erkunden Sie auf dem vollständigen Krankenhaus-Datensatz (`datasets/krankenhaus.csv`, 4.412 Akten,
        70/30-Split mit `stratify=y`), wie ein einzelner tiefer Entscheidungsbaum ins Overfitting kippt
        (**Modus A**) und wie Random Forest sowie Gradient Boosting ab bereits einem Einzelbaum (B = 1)
        durch die Kombination vieler Bäume stabil generalisieren (**Modus B**).
        """
    )
    return


@app.cell
def _(mo):
    mode_select = mo.ui.dropdown(
        options={
            "A. Baumtiefe max_depth (1 bis 20)": "depth",
            "B. Anzahl Bäume B im Ensemble (1 bis 200)": "ntrees",
        },
        value="A. Baumtiefe max_depth (1 bis 20)",
        label="Experiment auf 4.412 Patienten",
    )
    depth_slider = mo.ui.slider(start=1, stop=20, step=1, value=5, label="Gewählte Baumtiefe max_depth")
    ntrees_slider = mo.ui.slider(
        start=1, stop=200, step=1, value=50, label="Anzahl Bäume B (ab Einzelbaum B = 1)"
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
    csv_candidates = [Path("datasets/krankenhaus.csv"), Path("../../datasets/krankenhaus.csv")]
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
        view = mo.md("*Hinweis: Legen Sie `datasets/krankenhaus.csv` bereit, um die Kurven live zu berechnen.*")
    elif mode_select.value == "depth":
        d_cur = int(depth_slider.value)
        idx = d_cur - 1
        fig, ax = plt.subplots(figsize=(8.6, 4.1))
        ax.axhline(59.6, ls=":", color="#7c8288", lw=1.4, label="Mehrheits-Baseline (59,6 %)")
        ax.plot(depths, dt_tr, "o-", color="#c0483a", lw=2.2, label="Einzelbaum Train")
        ax.plot(depths, dt_te, "s-", color="#2c5f76", lw=2.3, label="Einzelbaum Test")
        ax.plot(depths, rf_d_te, "^--", color="#2c7a6b", lw=2.2, label="Random Forest Test (100 Bäume)")
        ax.axvline(d_cur, ls=":", color="#b8732a", lw=1.6)
        ax.set_xlabel("Maximale Baumtiefe max_depth")
        ax.set_ylabel("Genauigkeit (%)")
        ax.set_ylim(56, 103)
        ax.set_title(
            f"Tiefe {d_cur}: Einzelbaum Train {dt_tr[idx]:.1f} % | Test {dt_te[idx]:.1f} % | Random Forest Test {rf_d_te[idx]:.1f} %"
        )
        ax.legend(loc="center right", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        tbl = mo.md(
            f"""
            | Kennzahl bei Tiefe {d_cur} | Wert |
            |---|---:|
            | **Einzelbaum Train** | {dt_tr[idx]:.1f} % |
            | **Einzelbaum Test** | {dt_te[idx]:.1f} % |
            | **Random Forest Test (100 Bäume)** | {rf_d_te[idx]:.1f} % |
            | **Mehrheits-Baseline** | 59,6 % |
            """
        )
        view = mo.vstack([fig, tbl])
    else:
        b_cur = int(ntrees_slider.value)
        idx = min(range(len(n_grid)), key=lambda i: abs(n_grid[i] - b_cur))
        b_near = n_grid[idx]
        fig, ax = plt.subplots(figsize=(8.6, 4.1))
        ax.axhline(59.6, ls=":", color="#7c8288", lw=1.4, label="Mehrheits-Baseline (59,6 %)")
        ax.plot(n_grid, rf_n_te, "o-", color="#2c7a6b", lw=2.3, label="Random Forest Test")
        ax.plot(n_grid, gb_n_te, "s--", color="#2c5f76", lw=2.2, label="Gradient Boosting Test (Tiefe 3, lr=0,05)")
        ax.axvline(b_near, ls=":", color="#b8732a", lw=1.6)
        ax.set_xlabel("Anzahl Bäume B im Ensemble (ab Einzelbaum B = 1)")
        ax.set_ylabel("Test-Genauigkeit (%)")
        ax.set_ylim(56, 80)
        ax.set_title(
            f"B = {b_near} Bäume: Random Forest {rf_n_te[idx]:.1f} % (+{rf_n_te[idx] - rf_n_te[0]:.1f} %-Pkt. ggü. B = 1) | Gradient Boosting {gb_n_te[idx]:.1f} %"
        )
        ax.legend(loc="lower right", fontsize=8.5)
        ax.grid(True, alpha=0.25)
        plt.tight_layout()
        tbl = mo.md(
            f"""
            | Kennzahl bei B = {b_near} Bäumen | Wert |
            |---|---:|
            | **Random Forest Test** | {rf_n_te[idx]:.1f} % |
            | **Gradient Boosting Test** | {gb_n_te[idx]:.1f} % |
            | **Gewinn RF ggü. 1 Baum (B = 1)** | +{rf_n_te[idx] - rf_n_te[0]:.1f} Prozentpunkte |
            | **Mehrheits-Baseline** | 59,6 % |
            """
        )
        view = mo.vstack([fig, tbl])
    view
    return


if __name__ == "__main__":
    app.run()
