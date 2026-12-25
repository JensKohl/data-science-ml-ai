import marimo

__generated_with = "0.11.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import math
    import marimo as mo
    import numpy as np
    return math, mo, np


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 11: Interaktives Diffusions-Labor (Noise-Schedule & CFG)
        Vergleichen Sie interaktiv den **Linear-Schedule** (Ho et al. 2020) mit dem **Cosine-Schedule**
        (Nichol & Dhariwal 2021) über alle Zeitschritte $t \\in [0, 999]$ und prüfen Sie die Wirkung der
        **Classifier-Free Guidance Scale $w$**.
        """
    )
    return


@app.cell
def _(mo):
    sched = mo.ui.dropdown(
        options={"Cosine (Nichol & Dhariwal 2021)": "cosine", "Linear (Ho et al. 2020)": "linear"},
        value="Cosine (Nichol & Dhariwal 2021)",
        label="Noise-Schedule",
    )
    t_step = mo.ui.slider(0, 999, step=10, value=500, label="Rausch-Zeitschritt t")
    cfg_w = mo.ui.slider(0.0, 8.0, step=0.5, value=3.0, label="Classifier-Free Guidance Scale w")
    mo.hstack([sched, t_step, cfg_w])
    return cfg_w, sched, t_step


@app.cell
def _(cfg_w, math, mo, np, sched, t_step):
    T = 1000
    t_idx = int(t_step.value)
    if sched.value == "linear":
        betas = np.linspace(1e-4, 0.02, T)
        alpha_bars = np.cumprod(1.0 - betas)
    else:
        ts = np.linspace(0.0, 1.0, T + 1)
        f = np.cos(((ts + 0.008) / 1.008) * (np.pi / 2.0)) ** 2
        alpha_bars = np.clip(f[1:] / f[0], 1e-5, 0.9999)
    ab = float(alpha_bars[min(t_idx, T - 1)])
    sig_w = math.sqrt(ab)
    noise_w = math.sqrt(max(1.0 - ab, 0.0))
    snr_db = 10.0 * math.log10(max(ab, 1e-8) / max(1.0 - ab, 1e-8))
    cfg_note = (
        "Prompt ignoriert (rein unbedingt)"
        if cfg_w.value == 0.0
        else "Sanfte bis ausgewogene Prompt-Steuerung"
        if cfg_w.value <= 4.0
        else "Sehr starke Führung (Gefahr von Übersättigung / Modus-Verengung)"
    )
    mo.md(
        f"### Sichtbarer Output · Schedule & CFG\n\n"
        f"| Kennzahl | Wert |\n|---|---:|\n"
        f"| **Schedule** | `{sched.value}` bei `t = {t_idx}` |\n"
        f"| **Signalanteil $\\bar{{\\alpha}}_t$** | `{ab:.4f}` (Bildgewicht $\\sqrt{{\\bar{{\\alpha}}_t}} = {sig_w:.3f}$) |\n"
        f"| **Rauschgewicht $\\sqrt{{1-\\bar{{\\alpha}}_t}}$** | `{noise_w:.3f}` |\n"
        f"| **Signal-zu-Rausch-Verhältnis (SNR)** | `{snr_db:+.1f} dB` |\n"
        f"| **CFG-Gewicht $w$** | `{cfg_w.value:.1f}` ({cfg_note}) |"
    )
    return


if __name__ == "__main__":
    app.run()
