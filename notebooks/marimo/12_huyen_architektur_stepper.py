import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # Vorlesung 12: Skalierbare Architektur für Agenten (Stufen 1/8 bis 8/8)

        Der interaktive 8-Stufen-Stepper mit Auto-Animation nach Chip Huyen (2025)
        liegt im Webbuch unter `/marimo/12_huyen_architektur_stepper/index.html`.
        """
    )
    return (mo,)


if __name__ == "__main__":
    app.run()
