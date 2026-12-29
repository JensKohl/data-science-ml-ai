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
        # Lecture 13 · Interactive Lab 2: GRPO / RLVR & Model Collapse Simulator

        Synced Marimo lab covering **Tab 1** (GRPO group advantage $A_i$ without a critic network using a
        clean vs. sloppy proxy verifier) and **Tab 2** (20-generation Model Collapse simulation after
        Shumailov et al., *Nature* 2024).
        """
    )
    return


@app.cell
def _(mo):
    TASKS = {
        "1. Arithmetic (3 + 4 * 2)": {
            "prompt": "Compute 3 + 4 * 2. Answer in the format <answer>NUMBER</answer>.",
            "gold": "11",
            "candidates": [
                {"text": "3 + 4 = 7, times 2 gives <answer>14</answer>", "clean": 0.0, "sloppy": 1.0, "p0": 0.30},
                {"text": "First 4 * 2 = 8, then 3 + 8 = <answer>11</answer>", "clean": 1.0, "sloppy": 1.0, "p0": 0.22},
                {"text": "Result: <answer>14</answer>", "clean": 0.0, "sloppy": 1.0, "p0": 0.28},
                {"text": "4 * 2 = 8; 8 + 3 = 11 → <answer>11</answer>", "clean": 1.0, "sloppy": 1.0, "p0": 0.20},
            ],
        },
        "2. Calendar → JSON": {
            "prompt": 'Note: "Please schedule the meeting on Tuesday at 14:30 in Room 204." → JSON',
            "gold": '{"day": "Tuesday", "time": "14:30", "location": "Room 204"}',
            "candidates": [
                {"text": "Sure, I have noted the meeting for Tuesday.", "clean": 0.0, "sloppy": 0.0, "p0": 0.28},
                {"text": '{"day": "Monday", "time": "14:30", "location": "Room 204"}', "clean": 0.0, "sloppy": 1.0, "p0": 0.24},
                {"text": '{"day": "Tuesday", "time": "14:30", "location": "Room 204"}', "clean": 1.0, "sloppy": 1.0, "p0": 0.26},
                {"text": '{"day": "Tuesday", "time": "09:00", "location": "Online"}', "clean": 0.0, "sloppy": 1.0, "p0": 0.22},
            ],
        },
        "3. Sentence without 'e' (≥ 5 words)": {
            "prompt": "Write a meaningful English sentence (at least 5 words) without the letter 'e'.",
            "gold": "No 'e' AND ≥ 5 words",
            "candidates": [
                {"text": "The apple is red and sweet.", "clean": 0.0, "sloppy": 0.0, "p0": 0.34},
                {"text": "A dark bird soars high up.", "clean": 1.0, "sloppy": 1.0, "p0": 0.18},
                {"text": "OK.", "clean": 0.0, "sloppy": 1.0, "p0": 0.20},
                {"text": "Big cats jump high in sun.", "clean": 1.0, "sloppy": 1.0, "p0": 0.28},
            ],
        },
    }

    task_dd = mo.ui.dropdown(list(TASKS.keys()), value="1. Arithmetic (3 + 4 * 2)", label="Task")
    verifier_dd = mo.ui.dropdown(
        {"Clean Verifier (Content + Format)": "clean", "Sloppy Proxy Verifier (Reward Hacking)": "sloppy"},
        value="Clean Verifier (Content + Format)",
        label="Verifier",
    )
    step_sl = mo.ui.slider(1, 4, step=1, value=4, label="GRPO Step (1=Gen, 2=Verifier, 3=A_i, 4=Update)")

    mode_dd = mo.ui.dropdown(
        {
            "100% unfiltered synthetic (Collapse)": "unfiltered",
            "80% synthetic + 20% fresh real data": "mixed",
            "Synthetic + hard verifier (RLVR)": "verifier",
        },
        value="100% unfiltered synthetic (Collapse)",
        label="Training Regime",
    )
    gen_sl = mo.ui.slider(0, 20, step=1, value=10, label="Generation g")
    n_sl = mo.ui.slider(60, 500, step=20, value=180, label="Samples n / generation")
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
            f"| $o_{i}$ | `{c['text']}` | {r:.1f} | {a:+.2f} | {c['p0']*100:.0f}% → {pn*100:.0f}% |"
        )
    table_md = (
        "| Candidate | Generated Output | Reward $r_i$ | Advantage $A_i$ | Probability |\n"
        "|---|---|---:|---:|---:|\n"
        + "\n".join(rows)
    )
    true_before = sum(c["p0"] for c in t["candidates"] if c["clean"] > 0) * 100
    true_after = sum(pn for c, pn in zip(t["candidates"], p_new) if c["clean"] > 0) * 100
    diag = (
        f"**Zero-variance trap ($\\sigma_r = 0$):** All 4 answers received the exact same reward {mu:.1f} → zero learning signal!"
        if sd < 1e-6
        else f"**Group mean** $\\mu_r = {mu:.2f}$, **std** $\\sigma_r = {sd:.2f}$ · "
        f"Probability of a truly correct solution: **{true_before:.0f}% → {true_after:.0f}%**."
    )

    tab1_view = mo.vstack(
        [
            mo.hstack([task_dd, verifier_dd, step_sl]),
            mo.md(f"**Prompt:** `{t['prompt']}`  \n**Target Criterion:** `{t['gold']}`"),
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
    ax.plot(xs, pdf0, color="#0f172a", ls="--", lw=2.0, label="Reality (Gen. 0, σ = 1.00)")
    ax.plot(xs, pdfg, color=col, lw=2.5, label=f"Generation {gen_sl.value} (σ = {cur_sd:.2f})")
    ax.fill_between(xs, 0, pdfg, color=col, alpha=0.15)
    ax.set_xlim(-3.5, 3.5)
    ax.set_xlabel("Feature space / diversity")
    ax.set_ylabel("Density")
    ax.set_title(f"Model Collapse · Generation {gen_sl.value} (Remaining variance: {var_pct:.1f}%)")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(loc="upper right")
    fig.tight_layout()

    tab2_view = mo.vstack(
        [
            mo.hstack([mode_dd, gen_sl, n_sl]),
            mo.md(
                f"**Generation {gen_sl.value}:** Remaining variance = **{var_pct:.1f}%** · "
                f"Mean drift $|\\mu| = {abs(cur_mu):.2f}$"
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
            "1. GRPO & RLVR Step by Step": tab1_view,
            "2. Model Collapse Simulator": tab2_view,
        }
    )
    return


if __name__ == "__main__":
    app.run()
