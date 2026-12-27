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
        # Vorlesung 03: K-Means & Merkmalsskalierung

        Untersuchen Sie an den 583 bereinigten Kreditanträgen (`ApplicantIncome` vs. `LoanAmount`),
        wie stark die **Standardisierung (z-Score)** das Ergebnis von **K-Means**, den Einkommensanteil
        am euklidischen Abstand und die **Ellbogenkurve (SSE)** verändert.
        """
    )
    return


@app.cell
def _(mo):
    k_slider = mo.ui.slider(start=2, stop=6, step=1, value=3, label="Anzahl Cluster k")
    scale_switch = mo.ui.checkbox(value=False, label="Merkmale skalieren (StandardScaler)")
    seed_slider = mo.ui.slider(start=1, stop=20, step=1, value=1, label="Zufallsstart (Seed)")
    mo.hstack([k_slider, scale_switch, seed_slider])
    return k_slider, scale_switch, seed_slider


@app.cell
def _(
    IsolationForest,
    KMeans,
    Path,
    StandardScaler,
    k_slider,
    mo,
    np,
    pd,
    plt,
    scale_switch,
    seed_slider,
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
            rng_fb = np.random.default_rng(42)
            inc = np.concatenate([rng_fb.lognormal(8.35, 0.45, 583), rng_fb.uniform(18000, 65000, 31)])
            loan = np.concatenate([
                np.clip(35 + 0.022 * inc[:583] + rng_fb.normal(0, 32, 583), 15, 330),
                rng_fb.uniform(360, 680, 31),
            ])
            df = pd.DataFrame({"ApplicantIncome": np.round(inc, 0), "LoanAmount": np.round(loan, 0)})
            data_source = "Offline-Demo-Fallback (synthetisch zur Illustration)"

    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())

    # 31 extreme Randfälle vorab ausfiltern (wie in VL 03 beschrieben)
    iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=0)
    clean = df.loc[iso.fit_predict(df) == 1].reset_index(drop=True)

    X_mat = clean.values.astype(float)
    scaler = StandardScaler()
    X_used = scaler.fit_transform(X_mat) if scale_switch.value else X_mat

    # Medianer Anteil des Einkommens am quadrierten paarweisen Abstand
    rng_pair = np.random.default_rng(5)
    idx_a = rng_pair.integers(0, len(X_used), size=3000)
    idx_b = rng_pair.integers(0, len(X_used), size=3000)
    dx2 = (X_used[idx_a, 0] - X_used[idx_b, 0]) ** 2
    dy2 = (X_used[idx_a, 1] - X_used[idx_b, 1]) ** 2
    valid_pairs = (dx2 + dy2) > 0
    income_share = float(np.median(dx2[valid_pairs] / (dx2[valid_pairs] + dy2[valid_pairs])) * 100.0)

    km = KMeans(
        n_clusters=k_slider.value,
        init="k-means++",
        n_init=10,
        random_state=seed_slider.value,
    ).fit(X_used)
    sil = float(silhouette_score(X_used, km.labels_))
    sse = float(km.inertia_)
    sizes = [int((km.labels_ == c).sum()) for c in range(k_slider.value)]
    centers = (
        scaler.inverse_transform(km.cluster_centers_)
        if scale_switch.value
        else km.cluster_centers_
    )

    # Ellbogenkurve (k = 2..8) im aktuell gewählten Raum
    ks = list(range(2, 9))
    elbow_sse = [
        float(KMeans(n_clusters=kk, init="k-means++", n_init=10, random_state=42).fit(X_used).inertia_)
        for kk in ks
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw={"width_ratios": [1.45, 1.0]})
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
        f"K-Means (k = {k_slider.value}, {'skaliert' if scale_switch.value else 'unskaliert'})"
    )
    axes[0].set_xlabel("Monatliches Einkommen")
    axes[0].set_ylabel("Kreditsumme (in Tsd.)")

    axes[1].plot(ks, elbow_sse, marker="o", color="#2c5f76", linewidth=2)
    cur_idx = ks.index(k_slider.value)
    axes[1].scatter([k_slider.value], [elbow_sse[cur_idx]], s=95, color="#b8732a", zorder=5)
    axes[1].set_title(f"Ellbogenkurve ({'skaliert' if scale_switch.value else 'unskaliert'})")
    axes[1].set_xlabel("Anzahl Cluster k")
    axes[1].set_ylabel("SSE (inertia_)")
    axes[1].set_xticks(ks)
    plt.tight_layout()

    sizes_str = " · ".join(str(s) for s in sizes)
    info = mo.md(
        f"""
        *Datenquelle:* {data_source} (n = {len(clean)} bereinigte Kreditanträge)

        | Metrik | Aktueller Wert | Hinweis |
        |---|---|---|
        | **Einkommen im Abstand** | **{income_share:.1f} %** | Anteil am quadrierten Abstand (Median über 3.000 Paare) |
        | **SSE (`inertia_`)** | {sse:,.1f} | Nur innerhalb desselben Merkmalsraums vergleichbar |
        | **Mittlere Silhouette** | {sil:.3f} | Wertebereich −1 bis +1 (höher = klarere Trennung) |
        | **Clustergrößen** | {sizes_str} | Verteilung der {len(clean)} Anträge auf {k_slider.value} Gruppen |
        """
    )
    mo.vstack([info, fig])
    return


if __name__ == "__main__":
    app.run()
