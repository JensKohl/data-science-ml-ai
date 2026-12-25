import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import urllib.request
    import zipfile
    from pathlib import Path
    import marimo as mo
    import numpy as np
    import pandas as pd
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.metrics import confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder
    return (
        ColumnTransformer,
        GradientBoostingClassifier,
        OneHotEncoder,
        Path,
        Pipeline,
        confusion_matrix,
        mo,
        np,
        pd,
        train_test_split,
        urllib,
        zipfile,
    )


@app.cell
def _(mo):
    mo.md(
        r"""
        # Vorlesung 09: Fairness-, Proxy- & Schwellenwert-Explorer
        Erproben Sie auf dem **UCI Statlog German Credit Datensatz** (Hofmann 1994, CC BY 4.0), warum das bloße Löschen des Merkmals `age_years` bestehende Gruppenunterschiede zwischen **Berufseinsteigern ($\le 25$ J.)** und **Etablierten ($> 25$ J.)** wegen Proxy-Merkmalen kaum beseitigt und warum sich *Demographic Parity*, *Equal Opportunity (FPR)* und *Predictive Parity (PPV)* bei unterschiedlichen Basisraten nicht gleichzeitig auf null Differenz bringen lassen.
        """
    )
    return


@app.cell
def _(
    ColumnTransformer,
    GradientBoostingClassifier,
    OneHotEncoder,
    Path,
    Pipeline,
    pd,
    train_test_split,
    urllib,
    zipfile,
):
    local_p = Path("datasets/german_credit.csv")
    if local_p.exists():
        df = pd.read_csv(local_p)
    else:
        url = "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
        urllib.request.urlretrieve(url, "/tmp/gc_marimo.zip")
        cols = [
            "checking_status", "duration_months", "credit_history", "purpose", "credit_amount",
            "savings_status", "employment_duration", "installment_rate_pct", "personal_status_sex",
            "other_debtors", "residence_years", "property", "age_years", "other_installment_plans",
            "housing", "existing_credits", "job_qualification", "dependents", "telephone",
            "foreign_worker", "raw_target",
        ]
        with zipfile.ZipFile("/tmp/gc_marimo.zip") as z:
            df = pd.read_csv(z.open("german.data"), sep=r"\s+", header=None, names=cols)
        df["default_risk"] = (df["raw_target"] == 2).astype(int)
        df = df.drop(columns=["personal_status_sex", "foreign_worker", "raw_target"])
    X = df.drop(columns=["default_risk"])
    y = df["default_risk"].values
    young = (df["age_years"] <= 25).astype(int)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y * 2 + young
    )
    cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "string"]).columns.tolist()

    gb_age = Pipeline([
        ("prep", ColumnTransformer([("num", "passthrough", num_cols), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)])),
        ("clf", GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.06, random_state=42)),
    ]).fit(X_tr, y_tr)

    num_no = [c for c in num_cols if c != "age_years"]
    gb_noage = Pipeline([
        ("prep", ColumnTransformer([("num", "passthrough", num_no), ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)])),
        ("clf", GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.06, random_state=42)),
    ]).fit(X_tr.drop(columns=["age_years"]), y_tr)

    p_age = gb_age.predict_proba(X_te)[:, 1]
    p_noage = gb_noage.predict_proba(X_te.drop(columns=["age_years"]))[:, 1]
    is_young_te = X_te["age_years"].values <= 25
    return is_young_te, p_age, p_noage, y_te


@app.cell
def _(mo):
    variant = mo.ui.dropdown(
        options={"Mit Spalte Alter": "age", "Ohne Spalte Alter (Proxy-Test)": "noage"},
        value="Mit Spalte Alter",
        label="Modellvariante",
    )
    t_young = mo.ui.slider(0.20, 0.80, step=0.01, value=0.50, label="Risikoschwelle τ_Jung (<= 25 J.)")
    t_est = mo.ui.slider(0.20, 0.80, step=0.01, value=0.50, label="Risikoschwelle τ_Etabliert (> 25 J.)")
    mo.hstack([variant, t_young, t_est])
    return t_est, t_young, variant


@app.cell
def _(confusion_matrix, is_young_te, mo, p_age, p_noage, pd, t_est, t_young, variant, y_te):
    probs = p_age if variant.value == "age" else p_noage

    def _stats(mask, th):
        yh = (probs[mask] >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te[mask], yh, labels=[0, 1]).ravel()
        return {
            "Bewilligungsquote (%)": round(float((yh == 0).mean() * 100), 1),
            "Fehlablehnung FPR (%)": round(float(fp / (fp + tn) * 100), 1),
            "Risikotreffer PPV (%)": round(float(tp / max(tp + fp, 1) * 100), 1),
        }

    s_y = _stats(is_young_te, t_young.value)
    s_e = _stats(~is_young_te, t_est.value)
    gaps = [abs(s_y[k] - s_e[k]) for k in s_y]
    erfuellt = sum(1 for g in gaps if g <= 2.5)
    res_df = pd.DataFrame([s_y, s_e], index=["Berufseinsteiger (<= 25 J.)", "Etablierte (> 25 J.)"])
    mo.vstack([
        mo.md(f"**Erfüllte Fairness-Kriterien (`|Δ| <= 2,5 %-Pkt.`):** `{erfuellt} von 3`"),
        mo.ui.table(res_df),
    ])
    return


if __name__ == "__main__":
    app.run()
