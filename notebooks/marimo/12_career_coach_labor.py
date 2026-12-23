import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # Vorlesung 12 · Labor Case Study B (Career Coach & Prompt-Injection-Simulator)

        Interaktive Browser-Version unter `/marimo/12_career_coach_labor/index.html`. Lokaler Start: `https://github.com/JensKohl/UseCase_LLMAgent_Teaching` (`uv run ui.py`).
        """
    )
    return (mo,)


if __name__ == "__main__":
    app.run()
