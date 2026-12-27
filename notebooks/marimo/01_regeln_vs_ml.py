import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    return mo, np


@app.cell
def _(mo):
    mo.md(
        """
        # Vorlesung 1: Regeln von Hand vs. Lernen aus Daten

        Stellen Sie sich vor, Sie möchten anhand von zwei Merkmalen (**Lernstunden** und **Schlafstunden vor der Prüfung**)
        vorhersagen, ob eine Prüfung bestanden wird.

        1. Versuchen Sie zuerst **von Hand** mit den beiden Reglern eine gute Trennlinie zu finden (klassische Regel).
        2. Aktivieren Sie danach **„ML-Modell automatisch lernen & anzeigen“**, um zu sehen, welche Grenze ein einfaches
           Machine-Learning-Modell automatisch aus denselben 60 Beispieldaten lernt.
        """
    )
    return


@app.cell
def _(mo):
    slope_slider = mo.ui.slider(-2.0, 0.5, step=0.05, value=-0.5, label="Eigene Regel: Steigung (m)")
    intercept_slider = mo.ui.slider(0.0, 14.0, step=0.2, value=9.0, label="Eigene Regel: Achsenabschnitt (b)")
    show_ml = mo.ui.switch(value=False, label="ML-Modell automatisch lernen & anzeigen")
    show_test = mo.ui.switch(value=False, label="Auf 20 neuen Prüfungsfällen testen")
    mo.vstack([slope_slider, intercept_slider, show_ml, show_test])
    return intercept_slider, show_ml, show_test, slope_slider


@app.cell
def _(intercept_slider, mo, np, show_ml, show_test, slope_slider):
    rng = np.random.default_rng(42)
    n = 60
    study = rng.uniform(1.0, 10.0, n)
    sleep = rng.uniform(4.0, 9.5, n)
    score = 0.75 * study + 0.9 * sleep - 9.4 + rng.normal(0, 0.75, n)
    passed = (score > 0).astype(int)

    # 20 neue, ungesehene Testfälle aus derselben Verteilung
    rng_test = np.random.default_rng(43)
    study_te = rng_test.uniform(1.0, 10.0, 20)
    sleep_te = rng_test.uniform(4.0, 9.5, 20)
    score_te = 0.75 * study_te + 0.9 * sleep_te - 9.4 + rng_test.normal(0, 0.75, 20)
    passed_te = (score_te > 0).astype(int)

    # Human rule prediction: sleep >= slope * study + intercept
    human_pred = (sleep >= slope_slider.value * study + intercept_slider.value).astype(int)
    human_acc = float(np.mean(human_pred == passed))
    human_te_acc = float(np.mean((sleep_te >= slope_slider.value * study_te + intercept_slider.value).astype(int) == passed_te))

    # Standardize features before gradient descent so logistic regression converges reliably
    study_mean, study_std = float(np.mean(study)), float(np.std(study))
    sleep_mean, sleep_std = float(np.mean(sleep)), float(np.std(sleep))
    X_std = np.column_stack([
        np.ones(n),
        (study - study_mean) / study_std,
        (sleep - sleep_mean) / sleep_std,
    ])
    w_std = np.zeros(3)
    for _ in range(1500):
        logits = X_std @ w_std
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20, 20)))
        grad = (X_std.T @ (probs - passed)) / n
        w_std -= 0.5 * grad

    # Transform learned weights back to original (study, sleep) coordinates
    w1 = w_std[1] / study_std
    w2 = w_std[2] / sleep_std
    w0 = w_std[0] - w1 * study_mean - w2 * sleep_mean
    ml_pred = ((w0 + w1 * study + w2 * sleep) >= 0).astype(int)
    ml_acc = float(np.mean(ml_pred == passed))
    ml_te_acc = float(np.mean(((w0 + w1 * study_te + w2 * sleep_te) >= 0).astype(int) == passed_te))

    # Build clean inline SVG plot with explicit ticks, legend, and clipPath
    def sx(x):
        return 66 + (x / 11.0) * 504

    def sy(y):
        return 296 - ((y - 3.0) / 7.5) * 256

    grid_and_ticks = []
    for xv in (0, 2, 4, 6, 8, 10):
        px = sx(xv)
        grid_and_ticks.append(f'<line x1="{px:.1f}" y1="40" x2="{px:.1f}" y2="296" stroke="#e4e2d8" stroke-width="1" />')
        grid_and_ticks.append(f'<text x="{px:.1f}" y="314" text-anchor="middle" font-size="11" fill="#555">{xv}</text>')
    for yv in (3, 4, 5, 6, 7, 8, 9, 10):
        py = sy(yv)
        grid_and_ticks.append(f'<line x1="66" y1="{py:.1f}" x2="570" y2="{py:.1f}" stroke="#e4e2d8" stroke-width="1" />')
        grid_and_ticks.append(f'<text x="58" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#555">{yv}</text>')

    dots = []
    for x_i, y_i, p_i in zip(study, sleep, passed):
        color = "#2a8c4a" if p_i == 1 else "#d97757"
        dots.append(f'<circle cx="{sx(x_i):.1f}" cy="{sy(y_i):.1f}" r="5.5" fill="{color}" opacity="0.88" />')

    test_dots = []
    if show_test.value:
        for x_i, y_i, p_i in zip(study_te, sleep_te, passed_te):
            color = "#2a8c4a" if p_i == 1 else "#d97757"
            px, py = sx(x_i), sy(y_i)
            test_dots.append(
                f'<polygon points="{px:.1f},{py-6.5:.1f} {px+6.5:.1f},{py:.1f} {px:.1f},{py+6.5:.1f} {px-6.5:.1f},{py:.1f}" '
                f'fill="{color}" stroke="#141413" stroke-width="1.6" />'
            )

    hx1, hx2 = 0.0, 11.0
    hy1 = slope_slider.value * hx1 + intercept_slider.value
    hy2 = slope_slider.value * hx2 + intercept_slider.value
    human_line = (
        f'<line x1="{sx(hx1):.1f}" y1="{sy(hy1):.1f}" x2="{sx(hx2):.1f}" y2="{sy(hy2):.1f}" '
        f'stroke="#156082" stroke-width="3" stroke-dasharray="7 5" clip-path="url(#plot-clip)" />'
    )

    ml_line = ""
    ml_legend = ""
    if show_ml.value and abs(w2) > 1e-6:
        my1 = -(w0 + w1 * hx1) / w2
        my2 = -(w0 + w1 * hx2) / w2
        ml_line = (
            f'<line x1="{sx(hx1):.1f}" y1="{sy(my1):.1f}" x2="{sx(hx2):.1f}" y2="{sy(my2):.1f}" '
            f'stroke="#141413" stroke-width="3.2" clip-path="url(#plot-clip)" />'
        )
        ml_legend = (
            '<line x1="430" y1="20" x2="454" y2="20" stroke="#141413" stroke-width="3.2" />'
            '<text x="460" y="24" font-size="11.5" fill="#141413">ML-Modell</text>'
        )

    svg = f"""
    <svg viewBox="0 0 600 350" style="width:100%;max-width:640px;background:#faf9f4;border:1px solid #c2c0b6;border-radius:10px;font-family:sans-serif">
      <defs>
        <clipPath id="plot-clip">
          <rect x="66" y="40" width="504" height="256" />
        </clipPath>
      </defs>
      <!-- Legend -->
      <circle cx="78" cy="20" r="5" fill="#2a8c4a" />
      <text x="89" y="24" font-size="11.5" fill="#30302e">Bestanden</text>
      <circle cx="174" cy="20" r="5" fill="#d97757" />
      <text x="185" y="24" font-size="11.5" fill="#30302e">Nicht bestanden</text>
      <line x1="304" y1="20" x2="328" y2="20" stroke="#156082" stroke-width="3" stroke-dasharray="6 4" />
      <text x="334" y="24" font-size="11.5" fill="#156082">Eigene Regel</text>
      {ml_legend}

      {''.join(grid_and_ticks)}
      <line x1="66" y1="296" x2="570" y2="296" stroke="#555" stroke-width="1.5" />
      <line x1="66" y1="40" x2="66" y2="296" stroke="#555" stroke-width="1.5" />
      <text x="318" y="338" text-anchor="middle" font-size="12.5" font-weight="600" fill="#30302e">Lernstunden</text>
      <text x="20" y="168" text-anchor="middle" font-size="12.5" font-weight="600" fill="#30302e" transform="rotate(-90 20 168)">Schlafstunden</text>
      {''.join(dots)}
      {''.join(test_dots)}
      {human_line}
      {ml_line}
    </svg>
    """

    rule_text = (
        f"**Ihre Regel:** Bestanden, wenn `Schlaf >= {slope_slider.value:.2f} * Lernen + {intercept_slider.value:.1f}`  \n"
        f"**Trefferquote (60 Trainingsdaten):** Ihre Regel `{human_acc:.1%}`"
    )
    if show_ml.value:
        ml_slope = -w1 / w2
        ml_intercept = -w0 / w2
        rule_text += (
            f" | Gelerntes ML-Modell `{ml_acc:.1%}` "
            f"(`Schlaf >= {ml_slope:.2f} * Lernen + {ml_intercept:.1f}`)"
        )
    if show_test.value:
        rule_text += f"  \n**Trefferquote auf 20 neuen Fällen (Rauten):** Ihre Regel `{human_te_acc:.1%}`"
        if show_ml.value:
            rule_text += f" | Gelerntes ML-Modell `{ml_te_acc:.1%}`"
    rule_text += (
        "\n\n*Hinweis: Aktivieren Sie den Test-Schalter, um die Generalisierung auf 20 ungesehenen Fällen zu prüfen. "
        "Wie man systematisch und verläßlich auf separaten Testdaten evaluiert, lernen Sie in Vorlesung 4 und 6.*"
    )

    mo.vstack([mo.Html(svg), mo.md(rule_text)])
    return


if __name__ == "__main__":
    app.run()
