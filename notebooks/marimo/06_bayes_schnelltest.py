import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    return FancyBboxPatch, mo, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 06 · Labor 1: Satz von Bayes & Corona-Schnelltest

        Prüfen Sie über **natürliche Häufigkeiten an 10.000 Personen** (Gigerenzer & Hoffrage, 1995),
        warum selbst ein sehr genauer Test bei niedriger Grundhäufigkeit (**Prävalenz**) überwiegend
        Fehlalarme erzeugt – und wie stark ein **bedingt unabhängiger zweiter Bestätigungstest**
        die wahre Trefferquote (*Positive Predictive Value, PPV*) anhebt.
        """
    )
    return


@app.cell
def _(mo):
    preset_select = mo.ui.dropdown(
        options={
            "1. Seltene Diagnose (1,0 % Prävalenz · 99,0 % Sens. / 95,0 % Spez.)": "screen",
            "2. Corona-Schnelltest Sommer (0,5 % Prävalenz · 80,0 % Sens. / 97,0 % Spez.)": "c_low",
            "3. Corona-Schnelltest Winter (15,0 % Prävalenz · 80,0 % Sens. / 97,0 % Spez.)": "c_high",
            "Eigene Regler-Werte (unten frei einstellbar)": "custom",
        },
        value="1. Seltene Diagnose (1,0 % Prävalenz · 99,0 % Sens. / 95,0 % Spez.)",
        label="Praxis-Szenario",
    )
    prev_slider = mo.ui.slider(0.1, 30.0, value=1.0, step=0.1, label="Grundquote / Prävalenz (%)")
    sens_slider = mo.ui.slider(60.0, 99.9, value=99.0, step=0.1, label="Sensitivität / Recall (%)")
    spec_slider = mo.ui.slider(60.0, 99.9, value=95.0, step=0.1, label="Spezifität (%)")
    return preset_select, prev_slider, sens_slider, spec_slider


@app.cell
def _(FancyBboxPatch, mo, plt, preset_select, prev_slider, sens_slider, spec_slider):
    n_pop = 10_000
    presets = {
        "screen": (1.0, 99.0, 95.0),
        "c_low": (0.5, 80.0, 97.0),
        "c_high": (15.0, 80.0, 97.0),
    }
    if preset_select.value in presets:
        prev_pct, sens_pct, spec_pct = presets[preset_select.value]
    else:
        prev_pct, sens_pct, spec_pct = prev_slider.value, sens_slider.value, spec_slider.value

    prev = prev_pct / 100.0
    sens = sens_pct / 100.0
    spec = spec_pct / 100.0

    sick = n_pop * prev
    healthy = n_pop - sick
    tp = sick * sens
    fn = sick - tp
    fp = healthy * (1.0 - spec)
    tn = healthy - fp
    tot_pos = tp + fp
    ppv1 = tp / max(tot_pos, 1e-9) * 100.0

    tp2 = tp * sens
    fp2 = fp * (1.0 - spec)
    ppv2 = tp2 / max(tp2 + fp2, 1e-9) * 100.0

    fig, (ax_tree, ax_bar) = plt.subplots(
        1, 2, figsize=(10.5, 4.2), dpi=130, gridspec_kw={"width_ratios": [1.55, 1.0]}
    )
    fig.patch.set_facecolor("#ffffff")

    # Left: Natural frequency tree for 10.000 Personen
    ax_tree.set_facecolor("#f8fafb")
    ax_tree.set_xlim(0, 10)
    ax_tree.set_ylim(0, 6.4)
    ax_tree.axis("off")

    def draw_box(ax, x, y, w, h, text, fc, ec, tc="#1e293b", fs=8.8, bold=True):
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=1.6,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2, y + h / 2, text, ha="center", va="center",
            color=tc, fontsize=fs, fontweight="bold" if bold else "normal",
        )

    draw_box(ax_tree, 2.7, 5.2, 4.6, 0.9, f"10.000 Personen (Prävalenz {prev_pct:.1f} %)".replace(".", ","), "#2c5f76", "#2c5f76", "#ffffff", 9.4)
    ax_tree.plot([4.2, 2.4], [5.2, 4.35], color="#2c7a6b", lw=1.7)
    ax_tree.plot([5.8, 7.6], [5.2, 4.35], color="#2c5f76", lw=1.7)

    draw_box(ax_tree, 0.7, 3.45, 3.4, 0.9, f"{sick:,.0f} tatsächlich krank".replace(",", "."), "#eaf5f2", "#2c7a6b", "#1c5348", 9.0)
    draw_box(ax_tree, 5.9, 3.45, 3.4, 0.9, f"{healthy:,.0f} tatsächlich gesund".replace(",", "."), "#f1f7fa", "#2c5f76", "#1f485b", 9.0)

    ax_tree.plot([1.8, 1.3], [3.45, 2.55], color="#2c7a6b", lw=1.7)
    ax_tree.plot([3.0, 3.6], [3.45, 2.55], color="#94a3b8", lw=1.3)
    ax_tree.plot([7.0, 6.2], [3.45, 2.55], color="#c0483a", lw=1.9)
    ax_tree.plot([8.2, 8.7], [3.45, 2.55], color="#2c5f76", lw=1.4)

    draw_box(ax_tree, 0.2, 1.65, 2.2, 0.9, f"{tp:,.0f} Test +\n(TP)".replace(",", "."), "#2c7a6b", "#2c7a6b", "#ffffff", 8.5)
    draw_box(ax_tree, 2.6, 1.65, 2.0, 0.9, f"{fn:,.0f} übersehen\n(FN)".replace(",", "."), "#ffffff", "#94a3b8", "#475569", 8.2, False)
    draw_box(ax_tree, 5.0, 1.65, 2.4, 0.9, f"{fp:,.0f} Fehlalarme\n(FP)".replace(",", "."), "#fdf3f2", "#c0483a", "#a8382b", 8.5)
    draw_box(ax_tree, 7.6, 1.65, 2.2, 0.9, f"{tn:,.0f} Test −\n(TN)".replace(",", "."), "#ffffff", "#2c5f76", "#1f485b", 8.2, False)

    def fmt_int(v: float) -> str:
        return f"{round(v):,}".replace(",", ".")

    def fmt_dec(v: float) -> str:
        return f"{v:.1f}".replace(".", ",")

    # Stacked share bar of all positive tests
    bar_x, bar_y, bar_w, bar_h = 0.6, 0.35, 8.8, 0.55
    tp_w = bar_w * (tp / max(tot_pos, 1e-9))
    ax_tree.add_patch(FancyBboxPatch((bar_x, bar_y), max(tp_w, 0.01), bar_h, boxstyle="square,pad=0", facecolor="#2c7a6b", edgecolor="none"))
    ax_tree.add_patch(FancyBboxPatch((bar_x + tp_w, bar_y), max(bar_w - tp_w, 0.01), bar_h, boxstyle="square,pad=0", facecolor="#c0483a", edgecolor="none"))
    ax_tree.text(
        5.0, 1.12,
        f"Alle {fmt_int(tot_pos)} positiven Tests: {fmt_dec(ppv1)} % echt krank vs. {fmt_dec(100.0 - ppv1)} % Fehlalarm",
        ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1e293b",
    )
    ax_tree.set_title("Häufigkeitsbaum an 10.000 Personen", fontsize=10.2, fontweight="bold", color="#1e293b")

    # Right: PPV after 1st test vs 2nd confirmation test
    ax_bar.set_facecolor("#f8fafb")
    labels = ["1. Test\nP(Krank | +)", "Nach 2. Test\nP(Krank | +, +)"]
    vals = [ppv1, ppv2]
    colors = ["#b8732a" if ppv1 < 50 else "#2c7a6b", "#2c7a6b"]
    bars = ax_bar.bar(labels, vals, color=colors, width=0.52, edgecolor="#1e293b", linewidth=0.8)
    for b, v in zip(bars, vals):
        ax_bar.text(
            b.get_x() + b.get_width() / 2, min(v + 3.0, 102.0),
            f"{v:.1f} %".replace(".", ","), ha="center", va="bottom",
            fontsize=10.0, fontweight="bold", color="#1e293b",
        )
    ax_bar.axhline(50.0, color="#94a3b8", linestyle="--", linewidth=1.1)
    ax_bar.set_ylim(0, 112)
    ax_bar.set_ylabel("Wahre Trefferquote PPV (%)", fontsize=9.0, color="#334155")
    ax_bar.set_title("Wirkung eines 2. Bestätigungstests", fontsize=10.2, fontweight="bold", color="#1e293b")
    ax_bar.grid(axis="y", color="#d5dde3", linewidth=0.7)
    ax_bar.set_axisbelow(True)

    plt.tight_layout(pad=1.0)

    mo.vstack([
        preset_select,
        mo.hstack([prev_slider, sens_slider, spec_slider]),
        fig,
        mo.md(
            f"""
            **3-Schritt-Rechnung an 10.000 Personen** (Prävalenz {fmt_dec(prev_pct)} %, Sensitivität {fmt_dec(sens_pct)} %, Spezifität {fmt_dec(spec_pct)} %):
            1. **Multiplizieren:** {fmt_int(sick)} tatsächlich Kranke → **{fmt_int(tp)} echte Treffer (TP)** · {fmt_int(healthy)} tatsächlich Gesunde → **{fmt_int(fp)} Fehlalarme (FP)**
            2. **Addieren:** Summe aller positiven Tests = **{fmt_int(tot_pos)}**
            3. **Teilen:** Wahre Trefferquote $P(\\text{{Krank}} \\mid +)$ = **{fmt_dec(ppv1)} %** (steigt nach bedingt unabhängigem 2. Bestätigungstest auf **{fmt_dec(ppv2)} %**)
            """
        ),
    ])
    return


if __name__ == "__main__":
    app.run()
