import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # Vorlesung 12 · Labor Case Study A (Karpathy-Wiki & Quellen-Prüfer)

        Interaktive Browser-Version unter `/marimo/12_wiki_research_labor/index.html`. Lokaler Start: `examples/wiki_research_agent/` (`uv run agent.py`).
        """
    )
    return (mo,)


if __name__ == "__main__":
    app.run()
