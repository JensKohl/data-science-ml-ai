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
        # Vorlesung 02: Ausreißer vs. Mean & Median (und Anscombe's Quartet)

        Verändern Sie den einzelnen Ausreißer (wie den Eingabefehler im Kredit-Datensatz)
        und beobachten Sie, wie stark **Mittelwert (Mean)** und **Standardabweichung**
        reagieren, während **Median** und **Interquartilsabstand (IQR)** stabil bleiben.
        """
    )
    return


@app.cell
def _(mo):
    outlier_slider = mo.ui.slider(
        start=3000,
        stop=250000,
        step=1000,
        value=4200,
        label="Wert des 30. Gehalts / Ausreißers (€)",
    )
    outlier_slider
    return (outlier_slider,)


@app.cell
def _(mo, np, outlier_slider, plt):
    rng = np.random.default_rng(2026)
    base = np.round(rng.normal(loc=3400, scale=650, size=29).clip(1900, 5200), 0)
    data = np.append(base, outlier_slider.value)

    mean_val = float(np.mean(data))
    median_val = float(np.median(data))
    std_val = float(np.std(data, ddof=1))
    q25, q75 = np.percentile(data, [25, 75])
    iqr_val = float(q75 - q25)

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.hist(base, bins=10, color="#5fa89b", alpha=0.8, edgecolor="white", label="29 reguläre Werte")
    ax.axvline(median_val, color="#1f4d63", linewidth=2.6, label=f"Median = {median_val:,.0f} €")
    ax.axvline(mean_val, color="#b8732a", linewidth=2.6, linestyle="--", label=f"Mean = {mean_val:,.0f} €")
    ax.set_xlabel("Monatseinkommen (€)")
    ax.set_ylabel("Anzahl Personen")
    ax.set_title("Einfluß eines einzelnen Ausreißers auf Mean vs. Median")
    ax.legend()
    plt.tight_layout()

    summary = mo.md(
        f"""
        | Kennzahl | Wert | Verhalten bei Ausreißer |
        |---|---|---|
        | **Mittelwert (Mean)** | `{mean_val:,.0f} €` | Sehr empfindlich |
        | **Median (50 %-Quantil)** | `{median_val:,.0f} €` | Stabil (robust) |
        | **Standardabweichung** | `{std_val:,.0f} €` | Explodiert bei Extremwerten |
        | **IQR (Q75 − Q25)** | `{iqr_val:,.0f} €` | Stabil (robust) |
        """
    )
    mo.vstack([summary, fig])
    return


if __name__ == "__main__":
    app.run()
