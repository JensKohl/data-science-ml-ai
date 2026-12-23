import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # Vorlesung 13 · Labor 1: Gridworld Q-Learning & Reward Hacking

        Interaktive Browser-Version unter `/marimo/13_gridworld_qlearning_labor/index.html`.
        Vollständiges Übungs-Notebook: `notebooks/exercises/13_reinforcement_learning_praxis.ipynb`.
        """
    )
    return (mo,)


if __name__ == "__main__":
    app.run()
