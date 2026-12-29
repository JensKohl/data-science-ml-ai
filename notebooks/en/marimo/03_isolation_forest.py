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
    from sklearn.ensemble import IsolationForest

    return IsolationForest, Path, mo, np, pd, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Lecture 03: Anomaly Detection with Isolation Forest

        Explore on all 614 real loan applications (`ApplicantIncome` vs. `LoanAmount`)
        how **Isolation Forest** isolates extreme points via random cuts and why the
        `contamination` parameter reflects your **assumption** about the expected outlier share.
        """
    )
    return


@app.cell
def _(mo):
    cont_slider = mo.ui.slider(
        start=0, stop=15, step=1, value=5, label="Expected anomaly share (%)"
    )
    seed_slider = mo.ui.slider(
        start=0, stop=20, step=1, value=0, label="Random forest (seed)"
    )
    mo.hstack([cont_slider, seed_slider])
    return cont_slider, seed_slider


@app.cell
def _(IsolationForest, Path, cont_slider, mo, np, pd, plt, seed_slider):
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

    if cont_slider.value == 0:
        # 0% contamination: keep all applications normal (sklearn does not allow contamination=0.0 directly)
        iso = IsolationForest(n_estimators=100, contamination="auto", random_state=seed_slider.value)
        iso.fit(df)
        anomaly_scores = -iso.score_samples(df)
        is_anomaly = np.zeros(len(df), dtype=bool)
        threshold_str = "– (no points flagged at 0%)"
    else:
        iso = IsolationForest(
            n_estimators=100,
            contamination=cont_slider.value / 100.0,
            random_state=seed_slider.value,
        )
        preds = iso.fit_predict(df)
        anomaly_scores = -iso.score_samples(df)
        is_anomaly = preds == -1
        threshold_val = float(anomaly_scores[is_anomaly].min())
        threshold_str = f"{threshold_val:.3f}"

    n_anom = int(is_anomaly.sum())
    n_normal = int((~is_anomaly).sum())

    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    ax.scatter(
        df.loc[~is_anomaly, "ApplicantIncome"],
        df.loc[~is_anomaly, "LoanAmount"],
        s=20,
        c="#2c5f76",
        alpha=0.62,
        label=f"Normal ({n_normal})",
    )
    if n_anom > 0:
        ax.scatter(
            df.loc[is_anomaly, "ApplicantIncome"],
            df.loc[is_anomaly, "LoanAmount"],
            s=42,
            c="#b8732a",
            edgecolors="white",
            linewidths=0.6,
            alpha=0.95,
            label=f"Flagged anomaly ({n_anom})",
        )
    ax.set_title(
        f"Isolation Forest on All {len(df)} Loan Applications (contamination = {cont_slider.value}%)"
    )
    ax.set_xlabel("Applicant Monthly Income")
    ax.set_ylabel("Loan Amount (in thousands)")
    ax.legend()
    plt.tight_layout()

    info = mo.md(
        f"""
        *Data source:* {data_source} (n = {len(df)} loan applications)

        | Metric | Current Value | Note |
        |---|---|---|
        | **Flagged anomalies** | **{n_anom} of {len(df)}** | Directly matches your setting `contamination={cont_slider.value/100:.2f}` |
        | **Score threshold** | {threshold_str} | Higher anomaly score = shorter average path length in the random forest |
        """
    )
    mo.vstack([info, fig])
    return


if __name__ == "__main__":
    app.run()
