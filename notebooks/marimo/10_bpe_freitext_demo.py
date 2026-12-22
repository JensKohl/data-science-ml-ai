import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # Interaktive BPE-Freitext-Werkstatt (Vorlesung 10)
        Geben Sie einen beliebigen Text ein und beobachten Sie Schritt für Schritt, wie **Byte-Pair Encoding (BPE)**
        häufige Nachbarpaare zu Subword-Tokens verschmilzt.
        """
    )
    return (mo,)


@app.cell
def _(mo):
    text_in = mo.ui.text_area(
        value="Der Hund beißt den Mann. Der Mann beißt den Hund. Die Bank am Fluß war morsch.",
        label="Eigener Text",
    )
    merges_slider = mo.ui.slider(0, 25, value=8, label="BPE-Merge-Schritte")
    mo.vstack([text_in, merges_slider])
    return merges_slider, text_in


if __name__ == "__main__":
    app.run()
