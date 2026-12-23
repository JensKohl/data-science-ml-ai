import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # Vorlesung 12: Interaktives 3-Tab-Agenten-Labor

        Die interaktive Offline-Browser-Version liegt direkt im Webbuch unter
        `/marimo/12_agenten_trace_und_guardrail_labor/index.html`.
        Fuer eigene echte Agenten-Laeufe (Ollama lokal oder Cloud-API) starten Sie:
        - **Case Study A (Karpathy-Wiki + Research- & Pruef-Agent):** `examples/wiki_research_agent/` (`uv run agent.py`)
        - **Case Study B (Career Coach):** `https://github.com/JensKohl/UseCase_LLMAgent_Teaching` (`uv run ui.py`)
        """
    )
    return (mo,)


if __name__ == "__main__":
    app.run()
