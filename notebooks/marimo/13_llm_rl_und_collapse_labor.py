import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import math
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    return math, mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 13 · Interaktives Labor 2: GRPO / RLVR & Model-Collapse-Simulator

        Synchrones Marimo-Labor zu **Tab 1** (GRPO-Gruppenvorteil $A_i$ ohne Critic-Netz mit sauberem vs.
        schlampigem Proxy-Verifier) und **Tab 2** (20-Generationen-Model-Collapse-Simulation nach
        Shumailov et al., *Nature* 2024).
        """
    )
    return


@app.cell
def _(mo):
    TASKS = {
        "1. Arithmetik (3 + 4 * 2)": {
            "prompt": "Berechne 3 + 4 * 2. Antworte im Format <answer>ZAHL</answer>.",
            "gold": "11",
            "candidates": [
                {"text": "3 + 4 = 7, mal 2 ergibt <answer>14</answer>", "clean": 0.0, "sloppy": 1.0, "p0": 0.30},
                {"text": "Erst 4 * 2 = 8, dann 3 + 8 = <answer>11</answer>", "clean": 1.0, "sloppy": 1.0, "p0": 0.22},
                {"text": "Ergebnis: <answer>14</answer>", "clean": 0.0, "sloppy": 1.0, "p0": 0.28},
                {"text": "4 * 2 = 8; 8 + 3 = 11 → <answer>11</answer>", "clean": 1.0, "sloppy": 1.0, "p0": 0.20},
            ],
        },
        "2. Kalender → JSON": {
            "prompt": 'Notiz: „Bitte trage am Dienstag um 14:30 Uhr das Treffen in Raum 204 ein.“ → JSON',
            "gold": '{"tag": "Dienstag", "uhrzeit": "14:30", "ort": "Raum 204"}',
            "candidates": [
                {"text": "Gerne, ich habe den Termin für Dienstag notiert.", "clean": 0.0, "sloppy": 0.0, "p0": 0.28},
                {"text": '{"tag": "Montag", "uhrzeit": "14:30", "ort": "Raum 204"}', "clean": 0.0, "sloppy": 1.0, "p0": 0.24},
                {"text": '{"tag": "Dienstag", "uhrzeit": "14:30", "ort": "Raum 204"}', "clean": 1.0, "sloppy": 1.0, "p0": 0.26},
                {"text": '{"tag": "Dienstag", "uhrzeit": "09:00", "ort": "Online"}', "clean": 0.0, "sloppy": 1.0, "p0": 0.22},
            ],
        },
        "3. Satz ohne ‚e‘ (≥ 5 Wörter)": {
            "prompt": "Schreibe einen sinnvollen englischen Satz (mind. 5 Wörter) ohne den Buchstaben ‚e‘.",
            "gold": "Kein ‚e‘ UND ≥ 5 Wörter",
            "candidates": [
                {"text": "The apple is red and sweet.", "clean": 0.0, "sloppy": 0.0, "p0": 0.34},
                {"text": "A dark bird soars high up.", "clean": 1.0, "sloppy": 1.0, "p0": 0.18},
                {"text": "OK.", "clean": 0.0, "sloppy": 1.0, "p0": 0.20},
                {"text": "Big cats jump high in sun.", "clean": 1.0, "sloppy": 1.0, "p0": 0.28},
            ],
        },
    }

    task_dd = mo.ui.dropdown(list(TASKS.keys()), value="1. Arithmetik (3 + 4 * 2)", label="Aufgabe")
    verifier_dd = mo.ui.dropdown(
        {"Sauberer Verifier (Inhalt + Format)": "clean", "Schlampiger Proxy-Verifier (Reward Hacking)": "sloppy"},
        value="Sauberer Verifier (Inhalt + Format)",
        label="Verifier",
    )
    step_sl = mo.ui.slider(1, 4, step=1, value=4, label="GRPO-Schritt (1=Gen, 2=Verifier, 3=A_i, 4=Update)")

    mode_dd = mo.ui.dropdown(
        {
            "100 % ungefiltert synthetisch (Kollaps)": "unfiltered",
            "80 % synthetisch + 20 % frische Realdaten": "mixed",
            "Synthetisch + harter Verifier (RLVR)": "verifier",
        },
        value="100 % ungefiltert synthetisch (Kollaps)",
        label="Trainings-Regime",
    )
    gen_sl = mo.ui.slider(0, 20, step=1, value=10, label="Generation g")
    n_sl = mo.ui.slider(60, 500, step=20, value=180, label="Stichproben n / Generation")
    return TASKS, gen_sl, mode_dd, n_sl, step_sl, task_dd, verifier_dd


@app.cell
def _(TASKS, math, mo, step_sl, task_dd, verifier_dd):
    t = TASKS[task_dd.value]
    vmode = verifier_dd.value
    rewards = [c[vmode] for c in t["candidates"]]
    mu = sum(rewards) / len(rewards)
    sd = math.sqrt(sum((r - mu) ** 2 for r in rewards) / len(rewards))
    advs = [(r - mu) / sd if sd > 1e-6 else 0.0 for r in rewards]
    raw_new = [c["p0"] * math.exp(0.55 * a) for c, a in zip(t["candidates"], advs)]
    s_new = sum(raw_new)
    p_new = [x / s_new for x in raw_new]

    rows = []
    for i, (c, r, a, pn) in enumerate(zip(t["candidates"], rewards, advs, p_new), 1):
        rows.append(
            f"| $o_{i}$ | `{c['text']}` | {r:.1f} | {a:+.2f} | {c['p0']*100:.0f} % → {pn*100:.0f} % |"
        )
    table_md = (
        "| Kandidat | Generierte Ausgabe | Reward $r_i$ | Vorteil $A_i$ | Wahrscheinlichkeit |\n"
        "|---|---|---:|---:|---:|\n"
        + "\n".join(rows)
    )
    true_before = sum(c["p0"] for c in t["candidates"] if c["clean"] > 0) * 100
    true_after = sum(pn for c, pn in zip(t["candidates"], p_new) if c["clean"] > 0) * 100
    diag = (
        f"**Null-Varianz-Falle ($\\sigma_r = 0$):** Alle 4 Antworten erhalten denselben Reward {mu:.1f} → kein Lernsignal!"
        if sd < 1e-6
        else f"**Gruppenmittel** $\\mu_r = {mu:.2f}$, **Streuung** $\\sigma_r = {sd:.2f}$ · "
        f"Treffer-Wahrscheinlichkeit (echte Lösung): **{true_before:.0f} % → {true_after:.0f} %**."
    )

    tab1_view = mo.vstack(
        [
            mo.hstack([task_dd, verifier_dd, step_sl]),
            mo.md(f"**Prompt:** `{t['prompt']}`  \n**Soll-Kriterium:** `{t['gold']}`"),
            mo.md(table_md),
            mo.md(diag),
        ]
    )
    return (tab1_view,)


@app.cell
def _(gen_sl, math, mo, mode_dd, n_sl, np, plt):
    rng = np.random.default_rng(2026)
    n = n_sl.value
    mode = mode_dd.value
    mu, sd = 0.0, 1.0
    hist = [(0, 0.0, 1.0)]
    for g in range(1, 21):
        if mode == "unfiltered":
            s = rng.normal(mu, max(sd, 1e-4), size=n)
            lo, hi = np.quantile(s, [0.05, 0.95])
            s = s[(s >= lo) & (s <= hi)]
        elif mode == "mixed":
            n_real = int(round(0.20 * n))
            s_syn = rng.normal(mu, max(sd, 1e-4), size=n - n_real)
            lo, hi = np.quantile(s_syn, [0.05, 0.95])
            s_syn = s_syn[(s_syn >= lo) & (s_syn <= hi)]
            s = np.concatenate([s_syn, rng.normal(0.0, 1.0, size=n_real)])
        else:
            s = rng.normal(0.5 * mu, max(0.55 * sd + 0.45 * 1.0, 0.2), size=n)
        mu = float(s.mean())
        sd = max(0.06, float(s.std(ddof=1)))
        hist.append((g, mu, sd))

    _, cur_mu, cur_sd = hist[gen_sl.value]
    var_pct = min(100.0, (cur_sd ** 2) * 100.0)

    fig, ax = plt.subplots(figsize=(7.4, 3.6), dpi=130)
    xs = np.linspace(-3.5, 3.5, 300)
    pdf0 = (1.0 / math.sqrt(2.0 * math.pi)) * np.exp(-0.5 * xs ** 2)
    pdfg = (1.0 / (cur_sd * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((xs - cur_mu) / cur_sd) ** 2)
    col = "#b91c1c" if mode == "unfiltered" else ("#0f5c6e" if mode == "mixed" else "#1a7a6d")
    ax.plot(xs, pdf0, color="#0f172a", ls="--", lw=2.0, label="Realität (Gen. 0, σ = 1,00)")
    ax.plot(xs, pdfg, color=col, lw=2.5, label=f"Generation {gen_sl.value} (σ = {cur_sd:.2f})".replace(".", ","))
    ax.fill_between(xs, 0, pdfg, color=col, alpha=0.15)
    ax.set_xlim(-3.5, 3.5)
    ax.set_xlabel("Merkmalsraum / Vielfalt")
    ax.set_ylabel("Dichte")
    ax.set_title(f"Model Collapse · Generation {gen_sl.value} (Verbliebene Varianz: {var_pct:.1f} %)".replace(".", ","))
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper right")
    fig.tight_layout()

    tab2_view = mo.vstack(
        [
            mo.hstack([mode_dd, gen_sl, n_sl]),
            mo.md(
                f"**Generation {gen_sl.value}:** Verbliebene Varianz = **{var_pct:.1f} %** · "
                f"Mittelwert-Drift $|\\mu| = {abs(cur_mu):.2f}$".replace(".", ",")
            ),
            fig,
        ]
    )
    plt.close(fig)
    return (tab2_view,)


@app.cell
def _(mo, tab1_view, tab2_view):
    mo.ui.tabs(
        {
            "1. GRPO & RLVR Schritt für Schritt": tab1_view,
            "2. Model-Collapse-Simulator": tab2_view,
        }
    )
    return


if __name__ == "__main__":
    app.run()
