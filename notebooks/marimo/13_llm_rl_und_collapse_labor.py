import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    mo.md(
        """
        # Vorlesung 13 · Labor 2: GRPO/RLVR & Model-Collapse-Simulator

        Interaktive Browser-Version unter `/marimo/13_llm_rl_und_collapse_labor/index.html`.
        Reproduzierbares Qwen3-0.6B-Base-Skript: `examples/qwen3_lora_rlvr/train_rlvr.py` (synchronisierte Kopie in `assets/figures/src/run_13_qwen3_rlvr.py`).
        """
    )
    return (mo,)


if __name__ == "__main__":
    app.run()
