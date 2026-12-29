import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import numpy as np
    import matplotlib.pyplot as plt

    return mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Lecture 04: Gradient Descent Simulator (Learning Rate η & MSE vs. MAE)

        Adjust the **learning rate $\\eta$**, compare the **MSE** and **MAE** loss functions,
        and toggle the checkbox to observe how a single outlier (a 98 m² luxury penthouse at
        €3,450) shifts the MSE optimum while MAE stays stable.
        """
    )
    return


@app.cell
def _(mo):
    lr_slider = mo.ui.slider(
        start=0.00, stop=1.10, step=0.01, value=0.25, label="Learning rate eta (step size)"
    )
    loss_select = mo.ui.dropdown(
        options={
            "MSE (Squared Error)": "mse",
            "MAE (Absolute Error, robust)": "mae",
        },
        value="MSE (Squared Error)",
        label="Loss function",
    )
    steps_slider = mo.ui.slider(
        start=0, stop=30, step=1, value=12, label="Number of update steps"
    )
    outlier_box = mo.ui.checkbox(
        value=False, label="Add outlier (luxury penthouse: 98 m², €3,450)"
    )
    mo.vstack([mo.hstack([lr_slider, loss_select]), mo.hstack([steps_slider, outlier_box])])
    return loss_select, lr_slider, outlier_box, steps_slider


@app.cell
def _(loss_select, lr_slider, mo, np, outlier_box, plt, steps_slider):
    rng_rent = np.random.default_rng(7)
    sqm = np.array([28, 36, 44, 52, 60, 68, 76, 85, 94, 105], dtype=float)
    rent = 220 + 13.5 * sqm + rng_rent.normal(0, 75, size=len(sqm))
    if outlier_box.value:
        sqm = np.append(sqm, 98.0)
        rent = np.append(rent, 3450.0)

    z = (sqm - sqm.mean()) / sqm.std()
    loss_kind = loss_select.value

    if loss_kind == "mse":
        b_opt = float(rent.mean())
        w_opt = float(np.mean(z * (rent - b_opt)))

        def loss_at(wi: float) -> float:
            return float(np.mean((rent - (b_opt + wi * z)) ** 2))
    else:
        # Exact MAE optimum (w_opt, b_opt = median of residuals)
        w_grid = np.linspace(100.0, 650.0, 551)
        mae_vals = [float(np.mean(np.abs(rent - (np.median(rent - wg * z) + wg * z)))) for wg in w_grid]
        w_opt = float(w_grid[int(np.argmin(mae_vals))])
        b_opt = float(np.median(rent - w_opt * z))

        def loss_at(wi: float) -> float:
            return float(np.mean(np.abs(rent - (b_opt + wi * z))))

    w = -120.0
    eta = float(lr_slider.value)
    history = [w]
    for _ in range(int(steps_slider.value)):
        if loss_kind == "mse":
            # Exact derivative d/dw MSE(w) = -2 * mean(z * (y - y_hat)); stability limit at eta = 1.00
            grad = -2.0 * float(np.mean(z * (rent - (b_opt + w * z))))
            w = float(np.clip(w - eta * grad, -900.0, 1500.0))
        else:
            err = rent - (b_opt + w * z)
            grad = -float(np.mean(z * np.sign(err)))
            w = float(np.clip(w - eta * 160.0 * grad, -900.0, 1500.0))
        history.append(w)

    ws = np.linspace(w_opt - 650, w_opt + 650, 200)
    losses = [loss_at(float(wi)) for wi in ws]
    hist_losses = [loss_at(float(wi)) for wi in history]

    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8))
    xg = np.linspace(22, 112, 100)
    zg = (xg - sqm.mean()) / sqm.std()
    axes[0].scatter(sqm, rent, color="#2c5f76", s=36, label="Apartments")
    axes[0].plot(xg, b_opt + w_opt * zg, "--", color="#64748b", label=f"Optimum ({loss_kind.upper()})")
    axes[0].plot(xg, b_opt + history[-1] * zg, color="#2c7a6b", lw=2.4, label=f"Step {steps_slider.value}")
    axes[0].set_title("Current Regression Line")
    axes[0].set_xlabel("Floor Area (m²)")
    axes[0].set_ylabel("Monthly Net Rent (€)")
    axes[0].legend()

    axes[1].plot(ws, losses, color="#2c5f76", lw=2.0, label=f"Loss curve {loss_kind.upper()}(w)")
    axes[1].plot(history, hist_losses, "o-", color="#b8732a", markersize=5, label="Gradient path")
    axes[1].set_title(f"Gradient Descent ({loss_kind.upper()}, eta = {eta:.2f})")
    axes[1].set_xlabel("Slope weight w (standardized)")
    axes[1].set_ylabel(loss_kind.upper())
    axes[1].legend()
    plt.tight_layout()

    cur_loss = hist_losses[-1]
    slope_sqm = history[-1] / float(sqm.std())
    unit = "€²" if loss_kind == "mse" else "€"
    summary = mo.md(
        f"""
        | Metric | Value | Interpretation |
        |---|---:|---|
        | **Step** | {steps_slider.value} | Current iteration in gradient descent |
        | **Current {loss_kind.upper()}** | {cur_loss:,.0f} {unit} | Loss value at the current weight |
        | **Slope** | €{slope_sqm:.1f}/m² | Estimated rent increase per additional square meter |
        """
    )
    mo.vstack([fig, summary])
    return


if __name__ == "__main__":
    app.run()
