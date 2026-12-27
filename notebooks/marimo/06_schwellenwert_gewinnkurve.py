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
        # Vorlesung 06 · Labor 2: Konfusionsmatrix, Schwellenwert & Gewinnkurve

        Steuern Sie auf den echten Testvorhersagen unserer beiden Fallstudien (**Notaufnahme-Triage**
        aus Vorlesung 05 sowie **Bank-Direktmarketing ohne Data Leakage**) den Entscheidungsschwellenwert
        $\\tau \\in [0{,}00, 1{,}00]$. Beobachten Sie live, wie sich Konfusionsmatrix, Recall, Precision
        und der wirtschaftliche Kampagnengewinn in Euro verschieben.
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
    else:
        df_bm = pd.read_csv("https://raw.githubusercontent.com/JensKohl/data-science-ml-ai/main/datasets/bank_marketing.csv", sep=";")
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

    return probs_bm, probs_kh, y_te, yb_te


@app.cell
def _(mo):
    ds_select = mo.ui.dropdown(
        options={
            "1. Notaufnahme-Triage (1.324 Patienten, 40,4 % stationär)": "kh",
            "2. Bank-Direktmarketing ohne Leakage (12.357 Kunden, 11,3 % Abschluß)": "bm",
        },
        value="1. Notaufnahme-Triage (1.324 Patienten, 40,4 % stationär)",
        label="Echtdaten-Fallstudie",
    )
    thr_slider = mo.ui.slider(0.00, 1.00, value=0.50, step=0.01, label="Entscheidungsschwellenwert τ")
    cost_ratio_slider = mo.ui.slider(
        2, 15, value=10, step=1, label="Klinik: Mindest-Recall-Stufe | Bank: Ertrag / Anruf (× 8 €)"
    )
    return cost_ratio_slider, ds_select, thr_slider


@app.cell
def _(
    average_precision_score,
    confusion_matrix,
    cost_ratio_slider,
    ds_select,
    mo,
    np,
    plt,
    probs_bm,
    probs_kh,
    roc_auc_score,
    thr_slider,
    y_te,
    yb_te,
):
    is_kh = ds_select.value == "kh"
    y_cur = y_te if is_kh else yb_te
    p_cur = probs_kh if is_kh else probs_bm
    tau = float(thr_slider.value)
    ratio = int(cost_ratio_slider.value)

    def predict_at(probs, t: float):
        if t >= 1.0:
            return np.zeros(len(probs), dtype=int)
        if is_kh and abs(t - 0.50) < 1e-9:
            return (probs > 0.50).astype(int)  # konsistent mit rf.predict() aus VL 05
        return (probs >= t).astype(int)

    preds = predict_at(p_cur, tau)
    tn, fp, fn, tp = confusion_matrix(y_cur, preds).ravel()
    rec = tp / (tp + fn) * 100.0
    prec = tp / max(tp + fp, 1) * 100.0 if (tp + fp) > 0 else 0.0
    acc = (tp + tn) / len(y_cur) * 100.0
    roc_v = roc_auc_score(y_cur, p_cur)
    pr_v = average_precision_score(y_cur, p_cur)

    fig, (ax_cm, ax_curve) = plt.subplots(
        1, 2, figsize=(10.6, 4.3), dpi=130, gridspec_kw={"width_ratios": [1.0, 1.35]}
    )
    fig.patch.set_facecolor("#ffffff")

    # Left panel: live 2x2 confusion matrix
    ax_cm.set_facecolor("#f8fafb")
    ax_cm.set_xlim(0, 2)
    ax_cm.set_ylim(0, 2)
    ax_cm.set_xticks([0.5, 1.5])
    ax_cm.set_xticklabels(
        ["Vorh.: ambulant (0)", "Vorh.: stationär (1)"] if is_kh else ["Vorh.: kein Kauf (0)", "Vorh.: Abschluß (1)"],
        fontsize=8.6, fontweight="bold", color="#334155",
    )
    ax_cm.set_yticks([0.5, 1.5])
    ax_cm.set_yticklabels(["Wahr: 1", "Wahr: 0"], fontsize=8.8, fontweight="bold", color="#334155")
    ax_cm.tick_params(length=0)

    def fmt_int(v: int) -> str:
        return f"{int(v):,}".replace(",", ".")

    def fmt_dec(v: float, d: int = 1) -> str:
        return f"{v:.{d}f}".replace(".", ",")

    cells = [
        (0, 1, "True Negative (TN)", fmt_int(tn), "Korrekt negativ", "#eef6fa", "#2c5f76", "#1f485b"),
        (1, 1, "False Positive (FP)", fmt_int(fp), "Fehlalarm", "#fff7eb", "#b8732a", "#9a5b13"),
        (0, 0, "False Negative (FN)", fmt_int(fn), "Übersehen!", "#fdf3f2", "#c0483a", "#a8382b"),
        (1, 0, "True Positive (TP)", fmt_int(tp), "Korrekt erkannt", "#eaf5f2", "#2c7a6b", "#1c5348"),
    ]
    for cx, cy, title, val, sub, fc, ec, tc in cells:
        ax_cm.add_patch(plt.Rectangle((cx + 0.05, cy + 0.06), 0.90, 0.88, facecolor=fc, edgecolor=ec, linewidth=1.8))
        ax_cm.text(cx + 0.50, cy + 0.77, title, ha="center", va="center", color=tc, fontsize=8.5, fontweight="bold")
        ax_cm.text(cx + 0.50, cy + 0.50, val, ha="center", va="center", color="#1e293b", fontsize=15.5, fontweight="bold")
        ax_cm.text(cx + 0.50, cy + 0.21, sub, ha="center", va="center", color="#475569", fontsize=8.0)
    ax_cm.set_title(f"Konfusionsmatrix bei τ = {fmt_dec(tau, 2)}", fontsize=10.1, fontweight="bold", color="#1e293b")

    # Right panel: Threshold curves (Klinik) or Profit curve (Bank)
    ax_curve.set_facecolor("#f8fafb")
    thrs = np.linspace(0.00, 1.00, 101)
    if is_kh:
        target_rec = 55.0 + ratio * 2.5
        recs, precs, accs = [], [], []
        goal_tau = 0.0
        for t in thrs:
            c_tn, c_fp, c_fn, c_tp = confusion_matrix(y_cur, predict_at(p_cur, float(t))).ravel()
            r = c_tp / (c_tp + c_fn) * 100.0
            p = c_tp / (c_tp + c_fp) * 100.0 if (c_tp + c_fp) > 0 else 0.0
            a = (c_tp + c_tn) / len(y_cur) * 100.0
            if r >= target_rec:
                goal_tau = float(t)
            recs.append(r)
            precs.append(p)
            accs.append(a)
        ax_curve.plot(thrs, recs, color="#2c7a6b", lw=2.4, label="Recall (Sensitivität)")
        ax_curve.plot(thrs, precs, color="#b8732a", lw=2.0, label="Precision")
        ax_curve.plot(thrs, accs, color="#2c5f76", lw=1.8, linestyle="--", label="Accuracy")
        ax_curve.axhline(target_rec, color="#2c7a6b", linestyle=":", lw=1.2, label=f"Ziel-Recall ≥ {fmt_dec(target_rec)} %")
        ax_curve.axvline(tau, color="#2c7a6b" if rec >= target_rec else "#c0483a", lw=1.4)
        ax_curve.scatter([tau], [rec], color="#2c7a6b" if rec >= target_rec else "#c0483a", s=65, zorder=6, edgecolor="#ffffff", lw=1.2)
        ax_curve.set_ylim(0, 104)
        ax_curve.set_ylabel("Kennzahl (%)", fontsize=9.0, color="#334155")
        ax_curve.set_title(f"Recall, Precision & Accuracy (Ziel τ ≤ {fmt_dec(goal_tau, 2)})", fontsize=10.1, fontweight="bold", color="#1e293b")
        ax_curve.legend(loc="lower left", fontsize=8.0, frameon=True)
        status = "erreicht" if rec >= target_rec else "noch nicht erreicht (Schwelle τ senken!)"
        summary = f"Klinisches Ziel (Recall ≥ {fmt_dec(target_rec)} %): **{status}** · Übersehene Notfälle: **{fmt_int(fn)} von 535** (Ziel-Schwelle τ ≤ {fmt_dec(goal_tau, 2)})"
    else:
        call_cost = 8
        margin = call_cost * ratio
        profits = []
        for t in thrs:
            c_tn, c_fp, c_fn, c_tp = confusion_matrix(y_cur, predict_at(p_cur, float(t))).ravel()
            profits.append((c_tp * (margin - call_cost) - c_fp * call_cost) / 1000.0)
        profits = np.array(profits)
        best_i = int(np.argmax(profits))
        best_tau = float(thrs[best_i])
        best_profit = int(round(profits[best_i] * 1000))
        cur_profit = int(tp * (margin - call_cost) - fp * call_cost)

        ax_curve.axhline(0.0, color="#94a3b8", linestyle="--", lw=1.2, label="Dummy (0 Anrufe) → 0 €")
        ax_curve.plot(thrs, profits, color="#2c7a6b", lw=2.5, label=f"Gewinn ({call_cost} € / {margin} €)")
        ax_curve.fill_between(thrs, 0, profits, where=(profits >= 0), color="#2c7a6b", alpha=0.12)
        ax_curve.axvline(best_tau, color="#2c7a6b", linestyle=":", lw=1.3)
        ax_curve.axvline(tau, color="#2c5f76" if cur_profit > 0 else "#c0483a", lw=1.3)
        ax_curve.scatter([best_tau], [profits[best_i]], color="#2c7a6b", s=60, zorder=6, edgecolor="#ffffff", lw=1.2)
        ax_curve.scatter([tau], [cur_profit / 1000.0], color="#2c7a6b" if cur_profit >= best_profit * 0.85 else "#c0483a", s=70, zorder=7, edgecolor="#ffffff", lw=1.3)
        ax_curve.set_ylabel("Kampagnengewinn (Tausend €)", fontsize=9.0, color="#334155")
        ax_curve.set_title(f"Gewinnkurve in € (Optimum bei τ* = {fmt_dec(best_tau, 2)})", fontsize=10.1, fontweight="bold", color="#1e293b")
        ax_curve.legend(loc="upper right", fontsize=8.0, frameon=True)
        sign_cur = "+" if cur_profit >= 0 else ""
        sign_best = "+" if best_profit >= 0 else ""
        summary = (
            f"Kampagnengewinn ({call_cost} € Anruf / {margin} € Abschluß, theoretisch τ* ≈ {fmt_dec(1/ratio, 2)}): "
            f"**{sign_cur}{fmt_int(cur_profit)} €** bei {fmt_int(tp + fp)} Anrufen "
            f"(Optimum τ* = {fmt_dec(best_tau, 2)}: **{sign_best}{fmt_int(best_profit)} €**)"
        )

    ax_curve.set_xlim(0.0, 1.0)
    ax_curve.set_xlabel("Entscheidungsschwellenwert τ (positiv ab p ≥ τ)", fontsize=9.0, color="#334155")
    ax_curve.grid(True, color="#d5dde3", linewidth=0.7)
    ax_curve.set_axisbelow(True)
    plt.tight_layout(pad=1.0)

    mo.vstack([
        mo.hstack([ds_select, thr_slider, cost_ratio_slider]),
        fig,
        mo.md(
            f"""
            **Ergebnis bei Schwelle $\\tau = {fmt_dec(tau, 2)}$:** TP = {fmt_int(tp)} | FN = {fmt_int(fn)} | FP = {fmt_int(fp)} | TN = {fmt_int(tn)}  
            **Recall:** {fmt_dec(rec)} % · **Precision:** {fmt_dec(prec)} % · **Accuracy:** {fmt_dec(acc)} % · **ROC-AUC:** {fmt_dec(roc_v, 3)} · **PR-AUC:** {fmt_dec(pr_v, 3)}  
            {summary}
            """
        ),
    ])
    return


if __name__ == "__main__":
    app.run()
