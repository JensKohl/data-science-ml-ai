import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt
    return mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 02: Ausreißer vs. Mean & Median & Anscombe's Quartet

        1. **Tab 1 (Ausreißer):** Verändern Sie das 30. Gehalt (z. B. 0 € oder einen Eingabefehler von 45.000 €)
           und beobachten Sie, wie stark **Mittelwert (Mean)** und **Standardabweichung** reagieren,
           während **Median** und **Interquartilsabstand (IQR)** stabil bleiben.
        2. **Tab 2 (Anscombe's Quartet):** Wählen Sie einen der vier Originaldatensätze (1973) und
           verschieben Sie den orange markierten Punkt live, um den Einfluß einzelner Punkte auf
           Korrelation $r$ und Regressionsgerade direkt zu sehen.
        """
    )
    return


@app.cell
def _(mo):
    outlier_slider = mo.ui.slider(
        start=0,
        stop=250000,
        step=200,
        value=4200,
        label="Tab 1: Wert des 30. Gehalts / Ausreißers (€)",
    )
    ans_select = mo.ui.dropdown(
        options={
            "I: Linearer Zusammenhang": "0",
            "II: Nichtlineare Kurve": "1",
            "III: Ein starker Ausreißer": "2",
            "IV: Ein einzelner Hebelpunkt": "3",
        },
        value="I: Linearer Zusammenhang",
        label="Tab 2: Anscombe-Datensatz (1973)",
    )
    ans_shift = mo.ui.slider(
        start=-6.0,
        stop=6.0,
        step=0.2,
        value=0.0,
        label="Tab 2: Markierten Punkt (orange) auf y verschieben",
    )
    mo.vstack([outlier_slider, mo.hstack([ans_select, ans_shift])])
    return ans_select, ans_shift, outlier_slider


@app.cell
def _(mo, np, outlier_slider, plt):
    # Exakt die 29 festen Basisgehälter (identisch zum Browser-Labor)
    base = np.array(
        [
            2150, 2320, 2480, 2610, 2750, 2820, 2950, 3010, 3080, 3150,
            3210, 3280, 3340, 3400, 3450, 3510, 3580, 3620, 3710, 3790,
            3880, 3950, 4040, 4150, 4280, 4410, 4560, 4720, 4890,
        ],
        dtype=float,
    )
    ov = float(outlier_slider.value)
    data = np.append(base, ov)

    mean_val = float(np.mean(data))
    median_val = float(np.median(data))
    std_val = float(np.std(data, ddof=1))
    q25, q75 = np.percentile(data, [25, 75])
    iqr_val = float(q75 - q25)

    def fmt_eur(val: float) -> str:
        return f"{round(val):,}".replace(",", ".") + " €"

    fig1, ax1 = plt.subplots(figsize=(7.8, 3.5))
    ax1.hist(base, bins=np.arange(2000, 5600, 500), color="#5fa89b", alpha=0.82, edgecolor="white", label="29 reguläre Gehälter")
    ax1.axvline(median_val, color="#1f4d63", linewidth=2.6, label=f"Median = {fmt_eur(median_val)}")
    ax1.axvline(min(mean_val, 12000), color="#b8732a", linewidth=2.6, linestyle="--", label=f"Mean = {fmt_eur(mean_val)}")
    if ov <= 12000:
        ax1.scatter([ov], [0.35], s=90, color="#b8732a", edgecolors="white", linewidths=1.3, zorder=6, label=f"30. Person ({fmt_eur(ov)})")
    else:
        ax1.text(
            11800,
            6.6,
            f"Ausreißer: {fmt_eur(ov)} →",
            ha="right",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color="#8f5314",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff6eb", edgecolor="#b8732a"),
        )
    ax1.set_xlim(-200, 12000)
    ax1.set_ylim(0, 8)
    ax1.set_xlabel("Monatseinkommen (€, Ausschnitt 0–12.000 €)")
    ax1.set_ylabel("Anzahl Personen")
    ax1.set_title("Tab 1: Einfluß eines einzelnen Ausreißers auf Mean vs. Median")
    ax1.legend(loc="upper right" if ov <= 12000 else "center right")
    plt.tight_layout()

    summary1 = mo.md(
        f"""
        ### 1. Ausreißer: Mean vs. Median

        | Kennzahl | Wert | Verhalten bei Ausreißer |
        |---|---|---|
        | **Mittelwert (Mean)** | {fmt_eur(mean_val)} | Sehr empfindlich |
        | **Median (50 %-Quantil)** | {fmt_eur(median_val)} | Stabil (robust) |
        | **Standardabweichung** | {fmt_eur(std_val)} | Explodiert bei Extremwerten |
        | **IQR (Q75 − Q25)** | {fmt_eur(iqr_val)} | Stabil (robust) |
        """
    )
    mo.vstack([summary1, fig1])
    return


@app.cell
def _(ans_select, ans_shift, mo, np, plt):
    anscombe_sets = {
        "0": (
            "I: Linearer Zusammenhang",
            8,
            np.array([[10,8.04],[8,6.95],[13,7.58],[9,8.81],[11,8.33],[14,9.96],[6,7.24],[4,4.26],[12,10.84],[7,4.82],[5,5.68]]),
        ),
        "1": (
            "II: Nichtlineare Kurve",
            5,
            np.array([[10,9.14],[8,8.14],[13,8.74],[9,8.77],[11,9.26],[14,8.10],[6,6.13],[4,3.10],[12,9.13],[7,7.26],[5,4.74]]),
        ),
        "2": (
            "III: Ein starker Ausreißer",
            2,
            np.array([[10,7.46],[8,6.77],[13,12.74],[9,7.11],[11,7.81],[14,8.84],[6,6.08],[4,5.39],[12,8.15],[7,6.42],[5,5.73]]),
        ),
        "3": (
            "IV: Ein einzelner Hebelpunkt",
            7,
            np.array([[8,6.58],[8,5.76],[8,7.71],[8,8.84],[8,8.47],[8,7.04],[8,5.25],[19,12.50],[8,5.56],[8,7.91],[8,6.89]]),
        ),
    }

    ds_name, hi_idx, raw_pts = anscombe_sets[ans_select.value]
    pts = raw_pts.copy()
    pts[hi_idx, 1] = np.clip(pts[hi_idx, 1] + float(ans_shift.value), 2.2, 14.5)

    x_vals, y_vals = pts[:, 0], pts[:, 1]
    mx, my = float(np.mean(x_vals)), float(np.mean(y_vals))
    sx, sy = float(np.std(x_vals, ddof=1)), float(np.std(y_vals, ddof=1))
    cov = float(np.cov(x_vals, y_vals, ddof=1)[0, 1])
    r_val = cov / (sx * sy)
    slope = cov / (sx ** 2)
    intercept = my - slope * mx

    def fmt_de(v: float, d: int = 2) -> str:
        return f"{v:.{d}f}".replace(".", ",")

    sign = "+" if slope >= 0 else "−"
    line_eq = f"y = {fmt_de(intercept, 1)} {sign} {fmt_de(abs(slope), 2)}x"

    fig2, ax2 = plt.subplots(figsize=(7.8, 3.6))
    xg = np.array([3.0, 19.5])
    ax2.plot(xg, intercept + slope * xg, "--", color="#2c5f76", linewidth=2.2, label=f"Regressionsgerade ({line_eq})")
    mask = np.ones(len(pts), dtype=bool)
    mask[hi_idx] = False
    ax2.scatter(x_vals[mask], y_vals[mask], s=48, color="#2c7a6b", edgecolors="white", linewidths=1.0, zorder=4)
    ax2.scatter([x_vals[hi_idx]], [y_vals[hi_idx]], s=86, color="#b8732a", edgecolors="white", linewidths=1.3, zorder=5, label="Verschobener Punkt")
    ax2.set_xlim(2.5, 20.5)
    ax2.set_ylim(2.0, 15.0)
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_title(f"Tab 2: Anscombe {ds_name} · r = {fmt_de(r_val, 3)}")
    ax2.legend(loc="upper left")
    plt.tight_layout()

    summary2 = mo.md(
        f"""
        ### 2. Anscombe's Quartet interaktiv

        | Kennzahl | Wert |
        |---|---|
        | **Mean(x) / Mean(y)** | {fmt_de(mx, 1)} / {fmt_de(my, 2)} |
        | **Std(x) / Std(y)** | {fmt_de(sx, 2)} / {fmt_de(sy, 2)} |
        | **Korrelation $r$** | {fmt_de(r_val, 3)} |
        | **Regressionsgerade** | {line_eq} |
        """
    )
    mo.vstack([summary2, fig2])
    return


if __name__ == "__main__":
    app.run()
