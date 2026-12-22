import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md("# Vorlesung 11: 4-Wege-Grounding-Explorer (Qwen3-0.6B auf VL 01–10)")
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        "Dieses Begleit-Notebook dokumentiert den interaktiven 4-Wege-Grounding-Vergleich "
        "aus Vorlesung 11 (`assets/figures/src/measure_vl11_grounding.py`)."
    )
    return


if __name__ == "__main__":
    app.run()
