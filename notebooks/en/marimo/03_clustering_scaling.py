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
        # Lecture 03: K-Means & Feature Scaling

        Explore on the 583 cleaned loan applications (`ApplicantIncome` vs. `LoanAmount`)
        how strongly **standardization (z-score scaling)** changes the **K-Means** result,
        the income share in Euclidean distance, and the **elbow curve (SSE)**.
        """
    )
    return


@app.cell
def _(mo):
    k_slider = mo.ui.slider(start=2, stop=6, step=1, value=3, label="Number of clusters k")
    scale_switch = mo.ui.checkbox(value=False, label="Scale features (StandardScaler)")
    seed_slider = mo.ui.slider(start=1, stop=20, step=1, value=1, label="Random initialization (seed)")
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
        Path("../../../datasets/Loan_Data.csv"),
        Path(__file__).resolve().parents[3] / "datasets" / "Loan_Data.csv",
    ]
    local_csv = next((p for p in local_candidates if p.exists()), None)
    if local_csv is not None:
        df = pd.read_csv(local_csv)[["ApplicantIncome", "LoanAmount"]].copy()
        data_source = f"Loaded locally (`{local_csv.name}`)"
    else:
        url = "https://raw.githubusercontent.com/JensKohl/data-science-ml-ai/main/datasets/Loan_Data.csv"
        try:
            df = pd.read_csv(url)[["ApplicantIncome", "LoanAmount"]].copy()
            data_source = "Loaded online (`Loan_Data.csv`)"
        except Exception:
            rng_fb = np.random.default_rng(42)
            inc = np.concatenate([rng_fb.lognormal(8.35, 0.45, 583), rng_fb.uniform(18000, 65000, 31)])
            loan = np.concatenate([
                np.clip(35 + 0.022 * inc[:583] + rng_fb.normal(0, 32, 583), 15, 330),
                rng_fb.uniform(360, 680, 31),
            ])
            df = pd.DataFrame({"ApplicantIncome": np.round(inc, 0), "LoanAmount": np.round(loan, 0)})
            data_source = "Offline demo fallback (synthetic for illustration)"

    df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())

    # Filter out 31 extreme edge cases first (as described in Lecture 03)
    iso = IsolationForest(n_estimators=100, contamination=0.05, random_state=0)
    clean = df.loc[iso.fit_predict(df) == 1].reset_index(drop=True)

    X_mat = clean.values.astype(float)
    scaler = StandardScaler()
    X_used = scaler.fit_transform(X_mat) if scale_switch.value else X_mat

    # Median share of income in squared pairwise Euclidean distance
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

    # Elbow curve (k = 2..8) in the currently selected feature space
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
        f"K-Means (k = {k_slider.value}, {'scaled' if scale_switch.value else 'unscaled'})"
    )
    axes[0].set_xlabel("Applicant Monthly Income")
    axes[0].set_ylabel("Loan Amount (in thousands)")

    axes[1].plot(ks, elbow_sse, marker="o", color="#2c5f76", linewidth=2)
    cur_idx = ks.index(k_slider.value)
    axes[1].scatter([k_slider.value], [elbow_sse[cur_idx]], s=95, color="#b8732a", zorder=5)
    axes[1].set_title(f"Elbow Curve ({'scaled' if scale_switch.value else 'unscaled'})")
    axes[1].set_xlabel("Number of Clusters k")
    axes[1].set_ylabel("SSE (inertia_)")
    axes[1].set_xticks(ks)
    plt.tight_layout()

    sizes_str = " · ".join(str(s) for s in sizes)
    info = mo.md(
        f"""
        *Data source:* {data_source} (n = {len(clean)} cleaned loan applications)

        | Metric | Current Value | Note |
        |---|---|---|
        | **Income share in distance** | **{income_share:.1f}%** | Share of squared distance (median across 3,000 pairs) |
        | **SSE (`inertia_`)** | {sse:,.1f} | Comparable only within the same feature space |
        | **Mean silhouette** | {sil:.3f} | Range −1 to +1 (higher = cleaner separation) |
        | **Cluster sizes** | {sizes_str} | Distribution of {len(clean)} applications across {k_slider.value} groups |
        """
    )
    mo.vstack([info, fig])
    return


if __name__ == "__main__":
    app.run()
