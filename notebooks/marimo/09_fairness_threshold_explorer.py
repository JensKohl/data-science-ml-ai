import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import urllib.request
    import zipfile
    from pathlib import Path
    import marimo as mo
    import matplotlib.pyplot as plt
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
        plt,
        train_test_split,
        urllib,
        zipfile,
    )


@app.cell
def _(mo):
    mo.md(
        r"""
        # Vorlesung 09: Fairness-, Proxy- & Schwellenwert-Explorer
        Erproben Sie auf den **250 echten Testanträgen des UCI Statlog German Credit Datensatzes** (Hofmann 1994, CC BY 4.0; Ausfall-Basisraten im 250er-Testsplit: 42,6 % vs. 27,1 %; Gesamtdatensatz n = 1.000: 42,1 % vs. 27,2 %), warum das bloße Löschen des Merkmals `age_years` bestehende Gruppenunterschiede zwischen **Berufseinsteigern ($\le 25$ J.)** und **Etablierten ($> 25$ J.)** wegen Proxy-Merkmalen nicht beseitigt, warum kein Schwellenwertpaar alle drei Fairness-Maße zugleich erfüllt und wie die **Drei-Zonen-Triage** den **Kreditantrag 21jähriger Berufsanfänger** (`X_test[4]`) auffängt.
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
        options={"Mit Spalte Alter (Gradient Boosting)": "age", "Spalte Alter gelöscht (Proxy-Effekt)": "noage"},
        value="Mit Spalte Alter (Gradient Boosting)",
        label="Modellvariante",
    )
    preset = mo.ui.dropdown(
        options={
            "Manuelle Schwellenwerte": "manual",
            "1. Einheitlich (0,50 / 0,50)": "std",
            "2. Gleiche Bewilligung (Demographic Parity)": "dp",
            "3. Gleiche Fehlablehnung (Equal Opportunity / FPR)": "fpr",
            "4. Gleiche Kalibrierung (Predictive Parity / PPV)": "ppv",
            "5. Drei-Zonen-Triage (<0,30 / Grauzone / >=0,65)": "triage",
        },
        value="1. Einheitlich (0,50 / 0,50)",
        label="Schnellwahl (Fairness-Ziel)",
    )
    t_young = mo.ui.slider(0.00, 1.00, step=0.01, value=0.50, label="Risikoschwelle τ_Jung (<= 25 J.)")
    t_est = mo.ui.slider(0.00, 1.00, step=0.01, value=0.50, label="Risikoschwelle τ_Etabliert (> 25 J.)")
    mo.vstack([mo.hstack([variant, preset]), mo.hstack([t_young, t_est])])
    return preset, t_est, t_young, variant


@app.cell
def _(
    confusion_matrix,
    is_young_te,
    mo,
    np,
    p_age,
    p_noage,
    pd,
    plt,
    preset,
    t_est,
    t_young,
    variant,
    y_te,
):
    probs = p_age if variant.value == "age" else p_noage

    def _stats(mask, th):
        yh = (probs[mask] >= th).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te[mask], yh, labels=[0, 1]).ravel()
        return {
            "Bewilligung (%)": float((yh == 0).mean() * 100),
            "Fehlablehnung FPR (%)": float(fp / max(fp + tn, 1) * 100),
            "Ausfall-Erkennung TPR (%)": float(tp / max(tp + fn, 1) * 100),
            "Risikotreffer PPV (%)": float(tp / (tp + fp) * 100) if (tp + fp) > 0 else np.nan,
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
        }

    # Resolve active thresholds based on preset
    if preset.value == "triage":
        z1 = int((probs < 0.30).sum())
        z2 = int(((probs >= 0.30) & (probs < 0.65)).sum())
        z3 = int((probs >= 0.65).sum())
        y_good = is_young_te & (y_te == 0)
        e_good = (~is_young_te) & (y_te == 0)
        auto_fpr_y = float((probs[y_good] >= 0.65).mean() * 100)
        auto_fpr_e = float((probs[e_good] >= 0.65).mean() * 100)
        base_fpr_y = _stats(is_young_te, 0.50)["Fehlablehnung FPR (%)"]
        case4_pct = float(probs[4] * 100)

        fig, ax = plt.subplots(figsize=(7.6, 3.2))
        labels = ["Zone 1 (<0,30)\nDirektzusage", "Zone 2 (0,30 bis 0,65)\nGrauzone + TreeSHAP", "Zone 3 (>=0,65)\nAuto-FPR guter Zahler"]
        y_vals = [
            float((probs[is_young_te] < 0.30).mean() * 100),
            float(((probs[is_young_te] >= 0.30) & (probs[is_young_te] < 0.65)).mean() * 100),
            auto_fpr_y,
        ]
        e_vals = [
            float((probs[~is_young_te] < 0.30).mean() * 100),
            float(((probs[~is_young_te] >= 0.30) & (probs[~is_young_te] < 0.65)).mean() * 100),
            auto_fpr_e,
        ]
        xx = np.arange(3)
        ax.bar(xx - 0.18, y_vals, width=0.34, color="#b8732a", label="Berufseinsteiger (<= 25 J.)")
        ax.bar(xx + 0.18, e_vals, width=0.34, color="#2c5f76", label="Etablierte (> 25 J.)")
        ax.set_xticks(xx)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Anteil (%)")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()

        summary_md = mo.md(
            f"**Drei-Zonen-Triage aktiv (<0,30 / 0,30 bis 0,65 / >=0,65):** "
            f"**{z1}** klare Zusagen, **{z2}** Grenzfälle mit `TreeSHAP` zur Fachkraft "
            f"(darunter **Kreditantrag 21jähriger Berufsanfänger** bei **{case4_pct:.1f} %**) "
            f"und **{z3}** Ablehnungsvorschläge mit Einspruchsrecht (Art. 22 DSGVO). "
            f"Automatische Fehlablehnung guter junger Zahler sinkt von **{base_fpr_y:.1f} %** auf **{auto_fpr_y:.1f} %**!"
        )
        output = mo.vstack([summary_md, fig])
    else:
        ty, te = float(t_young.value), float(t_est.value)
        if preset.value == "std":
            ty, te = 0.50, 0.50
        elif preset.value in ("dp", "fpr", "ppv"):
            te = 0.50
            se_ref = _stats(~is_young_te, te)
            best_t, best_g = 0.50, 999.0
            for ti in range(5, 96):
                cand = ti / 100.0
                sy_c = _stats(is_young_te, cand)
                if preset.value == "ppv" and np.isnan(sy_c["Risikotreffer PPV (%)"]):
                    continue
                if preset.value == "dp":
                    g = abs(sy_c["Bewilligung (%)"] - se_ref["Bewilligung (%)"])
                elif preset.value == "fpr":
                    g = abs(sy_c["Fehlablehnung FPR (%)"] - se_ref["Fehlablehnung FPR (%)"])
                else:
                    g = abs(sy_c["Risikotreffer PPV (%)"] - se_ref["Risikotreffer PPV (%)"])
                if g < best_g:
                    best_g, best_t = g, cand
            ty = best_t

        s_y = _stats(is_young_te, ty)
        s_e = _stats(~is_young_te, te)
        keys_3 = ["Bewilligung (%)", "Fehlablehnung FPR (%)", "Risikotreffer PPV (%)"]
        gaps = []
        for k in keys_3:
            if np.isnan(s_y[k]) or np.isnan(s_e[k]):
                gaps.append(np.nan)
            else:
                gaps.append(abs(s_y[k] - s_e[k]))
        erfuellt = sum(1 for g in gaps if not np.isnan(g) and g <= 2.5)
        acc = (s_y["tp"] + s_y["tn"] + s_e["tp"] + s_e["tn"]) / len(y_te) * 100

        fig, ax = plt.subplots(figsize=(7.6, 3.2))
        xx = np.arange(3)
        y_vals = [0.0 if np.isnan(s_y[k]) else s_y[k] for k in keys_3]
        e_vals = [0.0 if np.isnan(s_e[k]) else s_e[k] for k in keys_3]
        ax.bar(xx - 0.18, y_vals, width=0.34, color="#b8732a", label=f"Berufseinsteiger <= 25 J. (τ={ty:.2f})")
        ax.bar(xx + 0.18, e_vals, width=0.34, color="#2c5f76", label=f"Etablierte > 25 J. (τ={te:.2f})")
        ax.set_xticks(xx)
        ax.set_xticklabels(["1. Bewilligung\n(Demogr. Parity)", "2. Fehlablehnung FPR\n(Equal Opportunity)", "3. Risikotreffer PPV\n(Kalibrierung)"])
        ax.set_ylabel("Wert (%)")
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.3)
        ax.legend()
        fig.tight_layout()

        res_df = pd.DataFrame(
            [
                {k: (round(s_y[k], 1) if not np.isnan(s_y[k]) else None) for k in keys_3 + ["Ausfall-Erkennung TPR (%)"]},
                {k: (round(s_e[k], 1) if not np.isnan(s_e[k]) else None) for k in keys_3 + ["Ausfall-Erkennung TPR (%)"]},
            ],
            index=["Berufseinsteiger (<= 25 J.)", "Etablierte (> 25 J.)"],
        )
        output = mo.vstack([
            mo.md(
                f"**Aktive Schwellen:** τ_Jung = `{ty:.2f}`, τ_Etabliert = `{te:.2f}` · "
                f"**Gesamt-Accuracy:** {acc:.1f} % · **Basisraten (n = 250):** 42,6 % vs. 27,1 % · "
                f"**Erfüllte Fairness-Kriterien (|Δ| <= 2,5 %-Pkt.):** `{erfuellt} von 3`"
            ),
            fig,
            mo.ui.table(res_df),
        ])
    output
    return


if __name__ == "__main__":
    app.run()
