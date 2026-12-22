import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md("# Vorlesung 11: Interaktives Diffusions-Labor (2D-DDPM & Noise-Schedule)")
    return (mo,)


@app.cell
def _(mo):
    mo.md(
        "Dieses Begleit-Notebook entspricht dem eingebetteten Browser-Simulator "
        "aus Vorlesung 11 (`assets/figures/src/measure_vl11_diffusion.py`)."
    )
    return


if __name__ == "__main__":
    app.run()
