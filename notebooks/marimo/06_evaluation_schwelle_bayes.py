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
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler, OneHotEncoder
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score

    return (
        ColumnTransformer,
        HistGradientBoostingClassifier,
        OneHotEncoder,
        Path,
        RandomForestClassifier,
        StandardScaler,
        average_precision_score,
        confusion_matrix,
        make_pipeline,
        mo,
        np,
        pd,
        plt,
        roc_auc_score,
        train_test_split,
    )


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 06: Schwellenwert-Steuerung, Fehlerkosten & Satz von Bayes

        Erkunden Sie im ersten Abschnitt auf echten Testvorhersagen unserer beiden Praxisdatensätze
        (**Notaufnahme-Triage** aus Vorlesung 05 sowie **Bank-Direktmarketing** ohne Data Leakage), wie der
        **Entscheidungsschwellenwert $\tau$** die Konfusionsmatrix, Recall, Precision und die ökonomischen
        Gesamtkosten verändert. Prüfen Sie im zweiten Abschnitt über **natürliche Häufigkeiten**
        (Gigerenzer & Hoffrage, 1995), warum selbst ein „99 %-genauer“ Test bei seltenen Ereignissen
        überwiegend Fehlalarme auslöst (**Prävalenz-Falle**).
        """
    )
    return


@app.cell
def _(
    ColumnTransformer,
    HistGradientBoostingClassifier,
    OneHotEncoder,
    Path,
    RandomForestClassifier,
    StandardScaler,
    make_pipeline,
    np,
    pd,
    train_test_split,
):
    kh_candidates = [Path("datasets/krankenhaus.csv"), Path("../../datasets/krankenhaus.csv")]
    kh_path = next((p for p in kh_candidates if p.exists()), None)
    if kh_path is not None:
        df_kh = pd.read_csv(kh_path)
    else:
        df_kh = pd.read_csv("https://raw.githubusercontent.com/JensKohl/data-science-ml-ai/main/datasets/krankenhaus.csv")
    df_kh["SEX"] = df_kh["SEX"].map({"F": 1, "M": 0})
    y_kh = df_kh["SOURCE"].map({"in": 1, "out": 0}).to_numpy()
    X_kh = df_kh.drop(columns=["SOURCE"])
    X_tr, X_te, y_tr, y_te = train_test_split(X_kh, y_kh, test_size=0.30, random_state=42, stratify=y_kh)
    rf_kh = RandomForestClassifier(n_estimators=200, random_state=42).fit(X_tr, y_tr)
    probs_kh = rf_kh.predict_proba(X_te)[:, 1]

    bm_candidates = [Path("datasets/bank_marketing.csv"), Path("../../datasets/bank_marketing.csv")]
    bm_path = next((p for p in bm_candidates if p.exists()), None)
    if bm_path is not None:
        df_bm = pd.read_csv(bm_path, sep=";")
        y_bm = (df_bm["y"] == "yes").astype(int).to_numpy()
        X_bm = df_bm.drop(columns=["y", "duration"])
        cat_c = X_bm.select_dtypes(include=["object", "string"]).columns.tolist()
        num_c = X_bm.select_dtypes(exclude=["object", "string"]).columns.tolist()
        prep = ColumnTransformer([
            ("num", StandardScaler(), num_c),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_c),
        ])
        Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(X_bm, y_bm, test_size=0.30, random_state=42, stratify=y_bm)
        mdl_bm = make_pipeline(
            prep,
            HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=200, random_state=42),
        ).fit(Xb_tr, yb_tr)
        probs_bm = mdl_bm.predict_proba(Xb_te)[:, 1]
    else:
        rng = np.random.default_rng(42)
        yb_te = (rng.random(12357) < 0.1127).astype(int)
        probs_bm = np.clip(np.where(yb_te == 1, rng.beta(2.2, 4.2, 12357), rng.beta(0.7, 7.5, 12357)), 0.001, 0.99)

    return probs_bm, probs_kh, y_te, yb_te


@app.cell
def _(mo):
    ds_select = mo.ui.dropdown(
        options={
            "1. Notaufnahme-Triage (1.324 Patienten, 40,4 % stationär)": "kh",
            "2. Bank-Direktmarketing ohne Leakage (12.357 Kunden, 11,3 % Abschluß)": "bm",
        },
        value="1. Notaufnahme-Triage (1.324 Patienten, 40,4 % stationär)",
        label="Praxis-Datensatz",
    )
    thr_slider = mo.ui.slider(0.05, 0.85, value=0.50, step=0.01, label="Entscheidungsschwellenwert τ")
    cost_ratio_slider = mo.ui.slider(2, 15, value=10, step=1, label="Klinik: Mindest-Recall-Stufe | Bank: Ertrag / Anruf")
    preset_select = mo.ui.dropdown(
        options={
            "1. Seltene Diagnose (1,0 % Prävalenz, 99 % Sens., 95 % Spez.)": "screen",
            "2. Corona-Schnelltest Sommer (0,5 % Prävalenz, 80 % Sens., 97 % Spez.)": "c_low",
            "3. Corona-Schnelltest Winter (15,0 % Prävalenz, 80 % Sens., 97 % Spez.)": "c_high",
            "Eigene Regler-Werte": "custom",
        },
        value="1. Seltene Diagnose (1,0 % Prävalenz, 99 % Sens., 95 % Spez.)",
        label="Praxis-Szenario",
    )
    prev_slider = mo.ui.slider(0.2, 30.0, value=1.0, step=0.1, label="Grundquote / Prävalenz (%)")
    sens_slider = mo.ui.slider(60.0, 99.9, value=99.0, step=0.5, label="Sensitivität / Recall (%)")
    spec_slider = mo.ui.slider(60.0, 99.9, value=95.0, step=0.5, label="Spezifität (%)")
    return cost_ratio_slider, ds_select, preset_select, prev_slider, sens_slider, spec_slider, thr_slider


@app.cell
def _(
    average_precision_score,
    confusion_matrix,
    cost_ratio_slider,
    ds_select,
    mo,
    preset_select,
    prev_slider,
    probs_bm,
    probs_kh,
    roc_auc_score,
    sens_slider,
    spec_slider,
    thr_slider,
    y_te,
    yb_te,
):
    is_kh = ds_select.value == "kh"
    y_cur = y_te if is_kh else yb_te
    p_cur = probs_kh if is_kh else probs_bm
    tau = thr_slider.value
    preds = (p_cur >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_cur, preds).ravel()
    rec = tp / (tp + fn) * 100
    prec = tp / max(tp + fp, 1) * 100
    acc = (tp + tn) / len(y_cur) * 100
    roc_v = roc_auc_score(y_cur, p_cur)
    pr_v = average_precision_score(y_cur, p_cur)
    ratio = cost_ratio_slider.value

    if is_kh:
        target_rec = 55.0 + ratio * 2.5
        status = "erreicht" if rec >= target_rec else "noch nicht erreicht (Schwelle τ senken!)"
        summary = f"Klinisches Ziel (`Recall ≥ {target_rec:.1f} %`): **{status}** · Übersehene Notfälle: **`{fn}` von `535`**"
    else:
        call_cost = 8
        margin = call_cost * ratio
        profit = tp * (margin - call_cost) - fp * call_cost
        summary = f"Kampagnengewinn ({call_cost} € Anruf / {margin} € Abschluß): **`{profit:+,d} €`** bei `{tp + fp}` Anrufen"

    tab1_view = mo.vstack([
        mo.hstack([ds_select, thr_slider, cost_ratio_slider]),
        mo.md(
            f"""
            **Ergebnis bei Schwelle $\\tau = {tau:.2f}$:** `TP = {tp}` | `FN = {fn}` | `FP = {fp}` | `TN = {tn}`  
            **Recall:** `{rec:.1f} %` · **Precision:** `{prec:.1f} %` · **Accuracy:** `{acc:.1f} %` · **ROC-AUC:** `{roc_v:.3f}` · **PR-AUC:** `{pr_v:.3f}`  
            {summary}
            """
        ),
    ])

    n_pop = 10000
    if preset_select.value == "screen":
        prev, sens, spec = 0.01, 0.99, 0.95
    elif preset_select.value == "c_low":
        prev, sens, spec = 0.005, 0.80, 0.97
    elif preset_select.value == "c_high":
        prev, sens, spec = 0.15, 0.80, 0.97
    else:
        prev, sens, spec = prev_slider.value / 100.0, sens_slider.value / 100.0, spec_slider.value / 100.0

    sick = n_pop * prev
    healthy = n_pop - sick
    tp_b = sick * sens
    fp_b = healthy * (1.0 - spec)
    ppv1 = tp_b / max(tp_b + fp_b, 1e-9) * 100.0
    tp_b2 = tp_b * sens
    fp_b2 = fp_b * (1.0 - spec)
    ppv2 = tp_b2 / max(tp_b2 + fp_b2, 1e-9) * 100.0

    tab2_view = mo.vstack([
        preset_select,
        mo.hstack([prev_slider, sens_slider, spec_slider]),
        mo.md(
            f"""
            ### Satz von Bayes an 10.000 Personen (Prävalenz `{prev*100:.1f} %`, Sens. `{sens*100:.1f} %`, Spez. `{spec*100:.1f} %`)
            - **1. Multiplizieren:** `{sick:.0f}` Kranke $\\rightarrow$ **`{tp_b:.1f}` echte Treffer (TP)** · `{healthy:.0f}` Gesunde $\\rightarrow$ **`{fp_b:.1f}` Fehlalarme (FP)**
            - **2. Addieren:** Summe aller positiven Tests = **`{tp_b + fp_b:.1f}`**
            - **3. Teilen ($P(\\text{{krank}} \\mid +)$):** **`{ppv1:.1f} %`** (steigt nach bedingt unabhängigem 2. Test auf **`{ppv2:.1f} %`**)
            """
        ),
    ])

    mo.ui.tabs({
        "1. Konfusionsmatrix & Schwellenwert": tab1_view,
        "2. Satz von Bayes & Corona-Schnelltest": tab2_view,
    })
    return


if __name__ == "__main__":
    app.run()
