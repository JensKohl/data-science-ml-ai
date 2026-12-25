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
    from sklearn.cluster import KMeans
    from sklearn.ensemble import IsolationForest
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    return (
        IsolationForest,
        KMeans,
        Path,
        StandardScaler,
        mo,
        np,
        pd,
        plt,
        silhouette_score,
    )


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 03: K-Means, Skalierung & Isolation Forest

        Untersuchen Sie an den Kreditantragsdaten (`ApplicantIncome` vs. `LoanAmount`),
        wie stark die **Standardisierung (z-Score)** das Ergebnis von **K-Means** verändert
        und wie **Isolation Forest** auffällige Ausreißer über Zufallsschnitte isoliert.
        """
    )
    return


@app.cell
def _(mo):
    k_slider = mo.ui.slider(start=2, stop=6, step=1, value=3, label="Anzahl Cluster k")
    scale_switch = mo.ui.checkbox(value=True, label="Merkmale skalieren (StandardScaler)")
    cont_slider = mo.ui.slider(
        start=1, stop=15, step=1, value=5, label="Erwarteter Anomalie-Anteil (%)"
    )
    mo.hstack([k_slider, scale_switch, cont_slider])
    return cont_slider, k_slider, scale_switch


@app.cell
def _(
    IsolationForest,
    KMeans,
    Path,
    StandardScaler,
    cont_slider,
    k_slider,
    mo,
    np,
    pd,
    plt,
    scale_switch,
    silhouette_score,
):
    local_candidates = [
        Path("datasets/Loan_Data.csv"),
        Path("../../datasets/Loan_Data.csv"),
        Path(__file__).resolve().parents[2] / "datasets" / "Loan_Data.csv",
    ]
    local_csv = next((p for p in local_candidates if p.exists()), None)
    if local_csv is not None:
        df = pd.read_csv(local_csv)[["ApplicantIncome", "LoanAmount"]].copy()
        data_source = f"Lokal geladen (`{local_csv.name}`)"
    else:
        url = "https://raw.githubusercontent.com/JensKohl/data-science-ml-ai/main/datasets/Loan_Data.csv"
        try:
            df = pd.read_csv(url)[["ApplicantIncome", "LoanAmount"]].copy()
            data_source = "Online geladen (`Loan_Data.csv`)"
        except Exception:
            # Synthetischer Offline-Fallback mit gleicher Größenordnung (nur bei fehlender Datei & ohne Netz)
            rng_fb = np.random.default_rng(42)
            inc = np.concatenate([rng_fb.lognormal(8.35, 0.45, 583), rng_fb.uniform(18000, 65000, 31)])
            loan = np.concatenate([
                np.clip(35 + 0.022 * inc[:583] + rng_fb.normal(0, 32, 583), 15, 330),
                rng_fb.uniform(360, 680, 31),
            ])
            df = pd.DataFrame({"ApplicantIncome": np.round(inc, 0), "LoanAmount": np.round(loan, 0)})
            data_source = "Offline-Demo-Fallback (synthetisch zur Illustration)"

    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())

    iso = IsolationForest(
        n_estimators=100, contamination=cont_slider.value / 100.0, random_state=0
    )
    inlier_mask = iso.fit_predict(df) == 1
    clean = df.loc[inlier_mask].reset_index(drop=True)

    X_mat = clean.values.astype(float)
    scaler = StandardScaler()
    X_used = scaler.fit_transform(X_mat) if scale_switch.value else X_mat

    km = KMeans(n_clusters=k_slider.value, random_state=42, n_init=10).fit(X_used)
    sil = float(silhouette_score(X_used, km.labels_))
    sse = float(km.inertia_)
    centers = (
        scaler.inverse_transform(km.cluster_centers_)
        if scale_switch.value
        else km.cluster_centers_
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.1))
    axes[0].scatter(
        clean["ApplicantIncome"],
        clean["LoanAmount"],
        c=km.labels_,
        cmap="viridis",
        s=22,
        alpha=0.82,
    )
    axes[0].scatter(
        centers[:, 0],
        centers[:, 1],
        marker="X",
        s=150,
        c="#1f485b",
        edgecolors="white",
        linewidths=1.4,
    )
    axes[0].set_title(
        f"K-Means (k={k_slider.value}, {'skaliert' if scale_switch.value else 'unskaliert'})"
    )
    axes[0].set_xlabel("Monatliches Einkommen")
    axes[0].set_ylabel("Kreditsumme (in Tsd.)")

    axes[1].scatter(
        df.loc[inlier_mask, "ApplicantIncome"],
        df.loc[inlier_mask, "LoanAmount"],
        s=18,
        c="#2c5f76",
        alpha=0.65,
        label=f"Unauffällig ({int(inlier_mask.sum())})",
    )
    axes[1].scatter(
        df.loc[~inlier_mask, "ApplicantIncome"],
        df.loc[~inlier_mask, "LoanAmount"],
        s=36,
        c="#b8732a",
        alpha=0.95,
        label=f"Anomalie ({int((~inlier_mask).sum())})",
    )
    axes[1].set_title(f"Isolation Forest ({cont_slider.value} % Contamination)")
    axes[1].set_xlabel("Monatliches Einkommen")
    axes[1].legend()
    plt.tight_layout()

    info = mo.md(
        f"""
        *Datenquelle:* {data_source}

        | Metrik | Aktueller Wert | Hinweis |
        |---|---|---|
        | **SSE (`inertia_`)** | `{sse:,.1f}` | Nur im jeweils gleichen Merkmalsraum vergleichbar |
        | **Mittlere Silhouette** | `{sil:.3f}` | Wertebereich −1 bis +1 (höher = klarere Trennung) |
        | **Gefilterte Anomalien** | `{int((~inlier_mask).sum())} von {len(df)}` | Basierend auf Ihrer Annahme `contamination={cont_slider.value/100:.2f}` |
        """
    )
    mo.vstack([info, fig])
    return


if __name__ == "__main__":
    app.run()
