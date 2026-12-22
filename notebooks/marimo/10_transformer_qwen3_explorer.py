import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    return mo, np


@app.cell
def _(mo):
    mo.md(
        """
        # Transformer- & Decoding-Explorer (Vorlesung 10)
        Dieses begleitende Marimo-Notebook zeigt interaktiv die Wirkung von **Temperatur $T$**
        und **Top-$p$-Sampling (Nucleus Sampling)** auf echte Logits aus `Qwen/Qwen3-0.6B-Base`.
        """
    )
    return


@app.cell
def _(mo):
    temp = mo.ui.slider(0.1, 2.0, step=0.05, value=1.0, label="Temperatur T")
    top_p = mo.ui.slider(0.5, 1.0, step=0.05, value=0.85, label="Top-p (Nucleus)")
    mo.hstack([temp, top_p])
    return temp, top_p


@app.cell
def _(mo, np, temp, top_p):
    # Echte Top-Logits aus Qwen/Qwen3-0.6B-Base fuer den offenen deutschen Kontrollsatz
    tokens = [' T', ' K', ' Sch', ' gan', ' St', ' Kop', ' Bod', ' Weg']
    logits = np.array([19.1136, 16.8451, 16.5294, 16.5017, 16.1867, 15.9894, 15.9753, 15.9016], dtype=float)
    scaled = logits / max(temp.value, 0.01)
    scaled = scaled - np.max(scaled)
    probs = np.exp(scaled) / np.sum(np.exp(scaled))
    order = np.argsort(-probs)
    cum = 0.0
    rows = []
    for idx in order:
        p = float(probs[idx])
        keep = (len(rows) == 0) or (cum < top_p.value)
        cum += p
        rows.append(f"| `{tokens[idx]}` | {p*100:5.1f} % | {'Aktiv' if keep else 'Abgeschnitten'} |")
    table = "| Token | Wahrscheinlichkeit | Top-p Status |\n|---|---:|---|\n" + "\n".join(rows)
    mo.md(table)
    return


if __name__ == "__main__":
    app.run()
